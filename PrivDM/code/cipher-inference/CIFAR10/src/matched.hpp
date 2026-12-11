// Frozen Flax U-Net for single-image, class-conditioned MNIST. All learned tensors
// are shared by SERVER. The initial noise and the class indicator belong to CLIENT.
#include <array>
#include <sstream>
struct StudyWeight {
    std::vector<u64> shape;
    span<u64> raw;
    AuthShare shared;
};
struct StudyPolicy { std::string silu, exp, recip, norm; };
struct StudyStep {
    int t, previous;
    double noise, inverse_signal, next_signal, next_noise;
    std::array<StudyPolicy,4> region;
    std::vector<u64> position;
};
struct StudyImage { u64 h, w, c; AuthShare value; };

static AuthShare study_resample_input(const StudyImage &x, u64 h, u64 w, bool up) {
    auto out = make_public_raw(h*w*x.c, 0);
    #pragma omp parallel for collapse(2)
    for (u64 i=0; i<x.h; ++i) for (u64 j=0; j<x.w; ++j) {
        const u64 row=up ? i*2+1 : i, col=up ? j*2+1 : j;
        for (u64 k=0; k<x.c; ++k) {
            u64 from=(i*x.w+j)*x.c+k, to=(row*w+col)*x.c+k;
            out.share[to]=x.value.share[from];
            out.tag[to]=x.value.tag[from];
        }
    }
    return out;
}

struct StudyUNet {
    std::map<std::string,StudyWeight> weights;
    std::map<std::string,StudyPolicy> sites;
    std::map<std::string,int> visited;
    AuthShare label;
    u64 height=28, width=28, channels=1, classes=10, expected_sites=100;
    bool modern_sampling=false;

    const StudyPolicy &policy(const std::string &site,const StudyPolicy &fallback) {
        if (sites.empty()) return fallback;
        if (++visited[site]!=1) throw std::runtime_error("duplicate site "+site);
        return sites.at(site);
    }

    void load() {
        study_correct_norm_scale=true; // Independent of legacy/modern sampling geometry.
        std::ifstream geometry("matched-geometry.txt");
        if (geometry) {
            modern_sampling=true;
            study_correct_norm_scale=true;
            if (!(geometry >> height >> width >> channels >> classes >> study_norm_groups >> study_norm_epsilon >> expected_sites))
                throw std::runtime_error("invalid matched geometry");
        }
        std::ifstream policy_file("site-policy.txt");
        if (policy_file) {
            std::string path;
            StudyPolicy op;
            while (policy_file >> path >> op.silu >> op.exp >> op.recip >> op.norm)
                if (!sites.emplace(path,op).second) throw std::runtime_error("duplicate site policy");
            if (!policy_file.eof() || sites.size()!=62) throw std::runtime_error("incomplete shallow site policy");
        }
        std::ifstream file("weights/index.txt");
        if (!file) throw std::runtime_error("missing frozen weight index");
        std::string key, name;
        size_t rank;
        while (file >> key >> name >> rank) {
            auto &entry=weights[key];
            entry.shape.resize(rank);
            u64 n=1;
            for (auto &d:entry.shape) { file >> d; n*=d; }
            entry.raw=read_words("weights/"+name,n,SERVER);
        }
        always_assert(weights.count("out_conv/kernel")==1);
    }

    void share() {
        for (auto &item:weights) {
            item.second.shared=authenticated_input_from_owner(item.second.raw,SERVER);
            item.second.raw=span<u64>(0);
        }
        clip_batch_check("study:model_shared");
    }

    StudyImage conv(const StudyImage &x,const std::string &name,int stride=1,bool up=false) {
        auto &weight=weights.at(name+"/kernel");
        const auto &s=weight.shape;
        always_assert(s.size()==4 && s[0]==s[1] && x.c==s[2]);
        const u64 out=s[3], k=s[0];
        const AuthShare *in=&x.value;
        auto padded=auth_alloc(0);
        u64 h=x.h,w=x.w,pad=k/2;
        if (up && modern_sampling) {
            h=2*x.h; w=2*x.w;
            padded=auth_alloc(h*w*x.c);
            for (u64 i=0;i<h;++i) for(u64 j=0;j<w;++j) for(u64 ch=0;ch<x.c;++ch) {
                const u64 a=((i/2)*x.w+j/2)*x.c+ch,b=(i*w+j)*x.c+ch;
                padded.share[b]=x.value.share[a]; padded.tag[b]=x.value.tag[a];
            }
            in=&padded;
        } else if (up || (stride==2 && !modern_sampling)) {
            h=up ? 2*x.h : x.h+1;
            w=up ? 2*x.w : x.w+1;
            pad=up ? 1 : 0;
            padded=study_resample_input(x,h,w,up);
            in=&padded;
        }
        auto result=conv_apply(1,h,w,x.c,out,k,stride,pad,*in,weight.shared,&weights.at(name+"/bias").shared);
        return {(h+2*pad-k)/stride+1,(w+2*pad-k)/stride+1,out,std::move(result)};
    }

    AuthShare dense(const AuthShare &x,const std::string &name) {
        auto &kernel=weights.at(name+"/kernel");
        always_assert(kernel.shape.size()==2 && x.share.size()==kernel.shape[0]);
        return linear_apply(1,kernel.shape[0],kernel.shape[1],x,kernel.shared,&weights.at(name+"/bias").shared);
    }

    StudyImage norm(const StudyImage &x,const std::string &name,const StudyPolicy &p) {
        return {x.h,x.w,x.c,study_norm(policy(name+"/groupnorm",p).norm,x.h,x.w,x.c,x.value,&weights.at(name+"/scale").shared,
                                       &weights.at(name+"/bias").shared)};
    }

    StudyImage act(StudyImage x,const std::string &site,const StudyPolicy &p) {
        x.value=study_activation(policy(site,p).silu,x.value);
        return x;
    }

    StudyImage attention(StudyImage x,const std::string &path,const StudyPolicy &p) {
        auto qkv=conv(norm(x,path+"/norm",p),path+"/to_qkv");
        const u64 c=x.c, n=x.h*x.w;
        std::array<AuthShare,3> part={auth_alloc(n*c),auth_alloc(n*c),auth_alloc(n*c)};
        #pragma omp parallel for
        for (u64 i=0; i<n*c; ++i) for (u64 j=0; j<3; ++j) {
            auto index=(i/c*3+j)*c+i%c;
            part[j].share[i]=qkv.value.share[index];
            part[j].tag[i]=qkv.value.tag[index];
        }
        auto k=transpose_auth_matrix(part[1],n,c);
        auto logits=scale_public(linear_matmul_apply(n,c,n,part[0],k),1/std::sqrt(double(c)));
        const auto &choice=policy(path+"/softmax",p);
        auto prob=study_softmax(choice.exp,choice.recip,n,n,logits);
        StudyImage attended{x.h,x.w,c,linear_matmul_apply(n,n,c,prob,part[2])};
        auto out=conv(attended,path+"/to_out");
        out.value=auth_add(out.value,x.value);
        return out;
    }

    StudyImage residual(const StudyImage &x,const AuthShare &time,const std::string &name,
                        const StudyPolicy &p) {
        auto y=conv(act(norm(x,name+"/GroupNorm_0",p),name+"/act_in",p),name+"/Conv_0");
        auto timing=dense(study_activation(policy(name+"/act_time",p).silu,time),name+"/Dense_0");
        auto &emb=weights.at(name+"/Embed_0/embedding");
        auto embedding=linear_apply(1,classes,y.c,label,emb.shared);
        auto condition=auth_add(timing,embedding);
        y.value=auth_add(y.value,broadcast_channels_nhwc(1,y.h,y.w,y.c,condition));
        y=conv(act(norm(y,name+"/GroupNorm_1",p),name+"/act_out",p),name+"/Conv_1");
        if (x.c==y.c) y.value=auth_add(y.value,x.value);
        else y.value=auth_add(y.value,conv(x,name+"/Conv_2").value);
        if (weights.count(name+"/AttentionBlock_0/to_qkv/kernel"))
            return attention(std::move(y),name+"/AttentionBlock_0",p);
        return y;
    }

    AuthShare predict(const AuthShare &input,const StudyStep &s) {
        visited.clear();
        auto te=dense(auth_from_public_vec(s.position),"time_mlp/layers_1");
        te=dense(study_activation(policy("act_time_mlp",s.region[3]).silu,te),"time_mlp/layers_3");
        auto x=conv({height,width,channels,auth_clone(input)},"init_conv");
        std::vector<StudyImage> skips{x};
        for (int i=0;;++i) {
            auto name="downs_"+std::to_string(i);
            if (!weights.count(name+"/Conv_0/kernel")) break;
            x=weights.count(name+"/GroupNorm_0/scale") ? residual(x,te,name,s.region[0]) : conv(x,name+"/Conv_0",2);
            skips.push_back(x);
        }
        for (int i=0;i<2;++i) x=residual(x,te,"mid_"+std::to_string(i),s.region[1]);
        for (int i=0;;++i) {
            auto name="ups_"+std::to_string(i);
            if (modern_sampling && weights.count(name+"/Conv_0/kernel") && !weights.count(name+"/GroupNorm_0/scale")) {
                x=conv(x,name+"/Conv_0",1,true); continue;
            }
            if (weights.count(name+"/ConvTranspose_0/kernel")) { x=conv(x,name+"/ConvTranspose_0",1,true); continue; }
            if (!weights.count(name+"/Conv_0/kernel")) break;
            always_assert(!skips.empty());
            auto skip=std::move(skips.back()); skips.pop_back();
            always_assert(x.h==skip.h && x.w==skip.w);
            x.value=concat_channels(1,x.h,x.w,x.c,x.value,skip.c,skip.value);
            x.c+=skip.c;
            x=residual(x,te,name,s.region[2]);
        }
        always_assert(skips.empty());
        auto result=conv(act(norm(x,"out_norm",s.region[3]),"act_final",s.region[3]),"out_conv").value;
        if (visited.size()!=sites.size()) throw std::runtime_error("not all registered function sites ran");
        return result;
    }
};

static int study_matched(int argc,char **argv) {
    init::from_args(argc,argv);
    StudyUNet net;
    net.load();
    auto noise=read_words("input.i64",net.height*net.width*net.channels,CLIENT), label=read_words("label.i64",net.classes,CLIENT);
    std::ifstream config("matched-policy.txt");
    int count=0;
    config >> count;
    always_assert(count>0 && count<=20);
    std::vector<StudyStep> schedule(count);
    for (auto &s:schedule) {
        config >> s.t >> s.previous >> s.noise >> s.inverse_signal >> s.next_signal >> s.next_noise;
        for (auto &p:s.region) config >> p.silu >> p.exp >> p.recip >> p.norm;
        s.position.resize(net.weights.at("time_mlp/layers_1/kernel").shape.at(0));
        for (auto &word:s.position) { int64_t signed_word=0; config >> signed_word; word=u64(signed_word); }
    }
    always_assert(bool(config));
    const int model_arg=find_arg(argc,argv,"--matched");
    const std::string model_name=model_arg>=0 && model_arg+1<argc ? argv[model_arg+1] : "";
    const bool full_policy=model_name.rfind("FairDDPM-",0)==0 || model_name.rfind("Cifar10-",0)==0;
    const bool time_routed=full_policy || model_name.rfind("MPCViT-",0)==0;
    std::vector<std::map<std::string,StudyPolicy>> per_step;
    if (time_routed) {
        std::ifstream input("site-policy-steps.txt");
        int total=0;
        if (!(input>>total) || total!=count || !net.sites.empty())
            throw std::runtime_error("missing or inconsistent MPCViT schedule");
        per_step.resize(count);
        for (int i=0;i<count;++i) {
            int t=0,n=0;
            if (!(input>>t>>n) || t!=schedule[i].t || n!=int(full_policy ? net.expected_sites : 62))
                throw std::runtime_error("wrong timestep or site count");
            for (int row=0;row<n;++row) {
                std::string site;
                StudyPolicy p;
                if (!(input>>site>>p.silu>>p.exp>>p.recip>>p.norm) || !per_step[i].emplace(site,p).second)
                    throw std::runtime_error("invalid timestep site");
            }
        }
        std::string trailing;
        if (input>>trailing) throw std::runtime_error("extra timestep sites");
    }
    study_start();
    net.share();
    start_total_eval_profile();
    function_profile_begin();
    auto x=authenticated_input_from_owner(noise,CLIENT);
    net.label=authenticated_input_from_owner(label,CLIENT);
    AuthShare first=auth_alloc(0);
    for (int i=0;i<count;++i) {
        const auto &s=schedule[i];
        function_profile_step=s.t;
        if (time_routed) {
            net.sites.swap(per_step[i]);
            if (party==CLIENT) std::cout<<"MPCViT-site-step "<<s.t<<" "<<net.sites.size()<<std::endl;
        }
        auto e=net.predict(x,s);
        if (i==0 && count==1) first=auth_clone(e);
        { FunctionCostScope sampler_scope("Scheduler","DDIM");
        auto clean=scale_public(auth_sub(x,scale_public(e,s.noise)),s.inverse_signal);
        clean=clamp_max_public(clamp_min_public(clean,-1,f),1,f);
        auto next=scale_public(clean,s.next_signal);
        x=auth_add(next,scale_public(e,s.next_noise));
        }
        if (party==CLIENT) std::cout<<"step"<<i+1<<" t="<<s.t<<" previous="<<s.previous<<std::endl;
    }
    auto output=[&]() { FunctionCostScope reveal_scope("FinalReveal","authenticated");
        return profiled_auth_reveal_to_owner_authenticated(x,CLIENT,OP_RECONSTRUCT); }();
    study_finish("request");
    if (party==CLIENT) write_words("output.i64",output);
    stop_total_eval_profile();
    if (party!=DEALER) print_profile_components_table();
    print_function_cost_profile();
    // The one-step equivalence check discloses its prediction only to CLIENT.
    // A full sampling request only discloses its final image.
    if (count==1) {
        auto pred=auth_reveal_to_owner_authenticated(first,CLIENT);
        if (party==CLIENT) write_words("prediction.i64",pred);
    }
    finalize::call();
    return 0;
}
