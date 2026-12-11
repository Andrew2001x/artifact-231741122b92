// All secret operations below use the authenticated DDPM2 primitives.
static AuthShare study_activation(const std::string &kind, const AuthShare &x) {
    FunctionCostScope function_scope("SiLU",kind,x.share.size());
    if (kind == "native") return silu_apply(x);
    if (kind == "s_relu") return clamp_min_public(x, 0, f);
    if (kind == "s_half") return scale_public(x, .5);
    if (kind == "s_secant") return study_table(x, study_tables.at(kind));
    if (kind == "s_even") {
        const auto &fit = study_tables.at(kind).coefficients.at(0);
        auto upper = clamp_max_public(x, 3, f);
        auto bounded = clamp_min_public(upper, -3, f);
        auto quadratic = scale_public(mul_qf(bounded, bounded), fit.at(1));
        auto core = auth_add(scale_public(bounded, .5), make_public_const(x.share.size(), fit.at(0), f));
        return auth_add(auth_add(core, quadratic), auth_sub(x, upper));
    }
    always_assert(kind == "s_gate");
    auto shifted = auth_add(x, make_public_const(x.share.size(), 3, f));
    auto bounded = clamp_max_public(clamp_min_public(shifted, 0, f), 6, f);
    return mul_qf(x, scale_public(bounded, 1.0 / 6));
}

static AuthShare study_exp(const std::string &kind, const AuthShare &x) {
    if (kind == "native") return chexp_softmax(x);
    FunctionCostScope function_scope("Exp",kind,x.share.size(),true);
    if (kind == "e_bucket") return study_table(x, study_tables.at(kind));
    if (kind == "e_cubic") {
        const auto &fit = study_tables.at(kind);
        auto value = make_public_raw(x.share.size(), 0);
        for (size_t i = 0; i < fit.knots.size(); ++i) {
            auto shifted = auth_sub(x, make_public_const(x.share.size(), fit.knots[i], f));
            auto u = clamp_min_public(shifted, 0, f);
            auto cube = mul_qf(u, mul_qf(u, u));
            value = auth_add(value, scale_public(cube, fit.coefficients.at(0).at(i)));
        }
        auto one = make_public_const(x.share.size(), 1, f);
        return auth_add(value, select_noopen(cmp_ge_public(x, 0), auth_sub(one, value)));
    }
    if (kind == "e_pow4") {
        auto base = clamp_min_public(auth_add(make_public_const(x.share.size(), 1, f),
                                              scale_public(x, 0.25)), 0, f);
        auto squared = mul_qf(base, base);
        return mul_qf(squared, squared);
    }
    always_assert(kind == "e_secant");
    auto value = study_table(x, study_tables.at(kind));
    return clamp_max_public(clamp_min_public(value, 0, f), 1, f);
}

static AuthShare study_recip(const std::string &kind, u64 cols, const AuthShare &sum) {
    if (kind == "native") return ss_reciprocal(sum, reciprocal_norm_iters_from_softmax_cols(cols));
    FunctionCostScope function_scope("Reciprocal",kind,sum.share.size(),true);
    return study_table(sum, study_tables.at(kind + "_" + std::to_string(cols)));
}

static AuthShare study_row_sum(u64 rows, u64 cols, const AuthShare &x) {
    auto sums = auth_alloc(rows);
    #pragma omp parallel for
    for (u64 i = 0; i < rows; ++i) {
        u128 value = 0, tag = 0;
        for (u64 j = 0; j < cols; ++j) {
            value += x.share[i * cols + j];
            tag += x.tag[i * cols + j];
        }
        sums.share[i] = value;
        sums.tag[i] = tag;
    }
    return sums;
}

static AuthShare study_softmax(const std::string &exp, const std::string &recip,
                              u64 rows, u64 cols, const AuthShare &x) {
    FunctionCostScope function_scope("AttentionNormalization",exp+"/"+recip,rows*cols);
    if (exp == "native") {
        always_assert(recip == "native");
        return softmax_cheb(rows, cols, x);
    }
    if (exp == "e_center1" || exp == "e_center2") {
        const double inverse_width = 1.0 / cols;
        if (exp == "e_center1") {
            always_assert(recip == "r_width");
            auto bounded = clamp_max_public(clamp_min_public(x, -1, f), 1, f);
            auto mean = scale_public(study_row_sum(rows, cols, bounded), inverse_width);
            auto centered = auth_sub(bounded, broadcast_rows(rows, cols, mean));
            auto weights = auth_add(make_public_const(rows * cols, 1, f), scale_public(centered, .5));
            return scale_public(weights, inverse_width);
        }
        auto mean = scale_public(study_row_sum(rows, cols, x), inverse_width);
        auto centered = auth_sub(x, broadcast_rows(rows, cols, mean));
        auto weights = auth_add(make_public_const(rows * cols, 1, f), centered);
        always_assert(recip == "r_meansec");
        weights = auth_add(weights, scale_public(mul_qf(centered, centered), .5));
        auto mean_weight = scale_public(study_row_sum(rows, cols, weights), inverse_width);
        auto inverse = scale_public(study_recip("r_secant", cols, mean_weight), inverse_width);
        return mul_qf(weights, broadcast_rows(rows, cols, inverse));
    }
    auto maxima = rowmax_share(rows, cols, x);
    auto weights = study_exp(exp, auth_sub(x, broadcast_rows(rows, cols, maxima)));
    auto sum = auth_alloc(rows);
    #pragma omp parallel for
    for (u64 i = 0; i < rows; ++i) {
        u128 a = 0, b = 0;
        for (u64 j = 0; j < cols; ++j) {
            a += weights.share[i * cols + j];
            b += weights.tag[i * cols + j];
        }
        sum.share[i] = a;
        sum.tag[i] = b;
    }
    auto inv = study_recip(recip, cols, sum);
    auto prob = mul_qf(weights, broadcast_rows(rows, cols, inv));
    if (recip == "r_residual") {
        auto missing = auth_sub(make_public_const(rows, 1, f), mul_qf(sum, inv));
        auto adjustment = scale_public(clamp_min_public(missing, 0, f), 1.0 / cols);
        prob = auth_add(prob, broadcast_rows(rows, cols, adjustment));
    }
    return prob;
}

static AuthShare study_norm(const std::string &kind, u64 h, u64 w, u64 c, const AuthShare &x,
                            const AuthShare *gain = nullptr, const AuthShare *bias = nullptr) {
    FunctionCostScope function_scope("GroupNorm",kind,h*w*c);
    study_matched_norm = true;
    study_norm_table = kind == "native" ? nullptr : &study_tables.at(kind);
    auto core = groupnorm_apply(1, h, w, c, x, study_norm_groups);
    study_norm_table = nullptr;
    if (!gain) return core;
    always_assert(bias && gain->share.size() == c && bias->share.size() == c);
    return auth_add(mul_qf(core, broadcast_channels_nhwc(1, h, w, c, *gain)),
                    broadcast_channels_nhwc(1, h, w, c, *bias));
}

static span<u64> read_words(const std::string &path, size_t n, int owner) {
    span<u64> data(n);
    if (party != owner) {
        zero_plain(data);
        return data;
    }
    std::ifstream stream(path, std::ios::binary);
    if (!stream || !stream.read(reinterpret_cast<char *>(data.data()), n * sizeof(u64))
        || stream.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("unexpected input size: " + path);
    }
    return data;
}

static void write_words(const std::string &path, const span<u64> &data) {
    std::ofstream file(path, std::ios::binary);
    if (!file.write(reinterpret_cast<const char *>(data.data()), data.size() * sizeof(u64)))
        throw std::runtime_error("cannot save " + path);
}

static int study_micro(int argc, char **argv) {
    study_norm_groups=get_arg_u64(argc,argv,"--groups",8);
    study_norm_epsilon=get_arg_double(argc,argv,"--epsilon",1e-6);
    study_correct_norm_scale=get_arg_u64(argc,argv,"--correct-norm-scale",0)!=0;
    const std::string op = get_arg_string(argc, argv, "--op", "");
    const std::string kind = get_arg_string(argc, argv, "--variant", "");
    const u64 h = get_arg_u64(argc, argv, "--h", 1), w = get_arg_u64(argc, argv, "--w", 1);
    const u64 c = get_arg_u64(argc, argv, "--c", 1), n = h * w * c;
    const bool affine = op == "norm_affine";
    init::from_args(argc, argv);
    auto raw = read_words("input.i64", n, CLIENT);
    auto x = authenticated_input_from_owner(raw, CLIENT);
    auto gain = auth_alloc(0), bias = auth_alloc(0);
    if (affine) {
        gain = authenticated_input_from_owner(read_words("gain.i64", c, SERVER), SERVER);
        bias = authenticated_input_from_owner(read_words("bias.i64", c, SERVER), SERVER);
    }
    if (party != DEALER) clip_batch_check("study:inputs");
    study_start();
    start_total_eval_profile();
    function_profile_begin();
    AuthShare y = auth_alloc(0);
    if (op == "calibrate") {
        if (kind == "identity") y = auth_clone(x);
        else if(kind=="tamper") {
            y=auth_clone(x);
            if(party==SERVER && n) y.share[0]+=1;
        }
        else if (kind == "scaled") y = scale_public(x, 1);
        else if (kind == "product") y = mul_qf(x, make_public_const(n, 1, f));
        else if (kind == "square") y = mul_qf(x,x);
        else if (kind == "fraction") y = scale_public(x, .3);
        else if (kind == "matmul") {
            always_assert(n==16);
            y=linear_matmul_apply(4,4,4,x,x);
        }
        else if (kind == "conv") {
            always_assert(h==2 && w==2 && c==2);
            auto kernel=auth_alloc(4);
            for(u64 i=0;i<4;++i) {kernel.share[i]=x.share[i];kernel.tag[i]=x.tag[i];}
            y=conv_apply(1,2,2,2,2,1,1,0,x,kernel,nullptr);
        }
        else if (kind == "conv3" || kind == "conv3_down") {
            always_assert(h==4 && w==4 && c==2);
            auto kernel=auth_alloc(36);
            for(u64 i=0;i<36;++i) {kernel.share[i]=x.share[i%n];kernel.tag[i]=x.tag[i%n];}
            y=conv_apply(1,4,4,2,2,3,kind=="conv3_down" ? 2 : 1,1,x,kernel,nullptr);
        }
        else if (kind == "nonnegative") y = cmp_public_multi_packed(x, {{0, false}}).front();
        else throw std::runtime_error("unknown calibration");
    } else if (op == "silu") y = study_activation(kind, x);
    else if (op == "exp") y = study_exp(kind, x);
    else if (op == "recip") y = study_recip(kind, get_arg_u64(argc, argv, "--cols", w), x);
    else if (op == "softmax") {
        auto split = kind.find('-');
        if (split != std::string::npos)
            y = study_softmax(kind.substr(0, split), kind.substr(split + 1), h, w, x);
        else
            y = study_softmax(kind == "native" ? kind : "e_secant", kind, h, w, x);
    }
    else if (op == "norm" || affine)
        y = study_norm(kind, h, w, c, x, affine ? &gain : nullptr, affine ? &bias : nullptr);
    else throw std::runtime_error("unknown operator " + op);
    if (party != DEALER) clip_batch_check("study:operator");
    study_finish("operator");
    auto output = auth_reveal_to_owner_authenticated(y, CLIENT);
    if (party == CLIENT) write_words("output.i64", output);
    stop_total_eval_profile();
    print_function_cost_profile();
    finalize::call();
    return 0;
}
