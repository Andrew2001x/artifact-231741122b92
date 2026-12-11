// Additive online-only counters. No changes to arithmetic, messages, or keys.
#include <map>
#include <tuple>
#include <iomanip>

struct FunctionCostStat {
    u64 calls=0, tx=0, rx=0, send_calls=0, recv_calls=0, elements=0, key_ms=0;
    double wall_ms=0.0;
};
using FunctionCostKey=std::tuple<std::string,std::string,std::string,int,std::string>;
static std::map<FunctionCostKey,FunctionCostStat> function_costs;
static bool function_profile_enabled=false;
static int function_profile_step=0;
static thread_local std::string function_profile_parent;
static u64 function_begin_tx=0,function_begin_rx=0,function_begin_key=0;
static u64 function_begin_sends=0,function_begin_receives=0;

static void function_profile_begin() {
    if (party==DEALER) return;
    function_profile_enabled=true;
    function_profile_step=0;
    function_begin_tx=peer->bytesSent(); function_begin_rx=peer->bytesReceived();
    function_begin_sends=peer->roundsSent(); function_begin_receives=peer->roundsReceived();
    function_begin_key=current_key_read_ms();
}

struct FunctionCostScope {
    bool active=false, primary=false;
    std::string category,variant,parent;
    int step=0;
    u64 tx=0,rx=0,sends=0,receives=0,key_ms=0,elements=0;
    std::chrono::steady_clock::time_point start;
    FunctionCostScope(const char *name,const std::string &choice,u64 n=0,bool detail=false)
        : active(party!=DEALER && function_profile_enabled),category(name),variant(choice),elements(n) {
        if (!active) return;
        parent=function_profile_parent; primary=!detail && parent.empty();
        if (primary) function_profile_parent=category;
        step=function_profile_step;
        tx=peer->bytesSent();rx=peer->bytesReceived();
        sends=peer->roundsSent();receives=peer->roundsReceived();key_ms=current_key_read_ms();
        start=std::chrono::steady_clock::now();
    }
    ~FunctionCostScope() {
        if (!active) return;
        auto end=std::chrono::steady_clock::now();
        auto &out=function_costs[FunctionCostKey{primary ? "function" : "detail",category,variant,step,parent}];
        out.calls++;out.elements+=elements;
        out.wall_ms+=std::chrono::duration<double,std::milli>(end-start).count();
        out.key_ms+=current_key_read_ms()-key_ms;
        out.tx+=peer->bytesSent()-tx;out.rx+=peer->bytesReceived()-rx;
        out.send_calls+=peer->roundsSent()-sends;out.recv_calls+=peer->roundsReceived()-receives;
        if (primary) function_profile_parent=parent;
    }
};

static void print_function_cost_profile() {
    if (party==DEALER) return;
    const auto flags=std::cout.flags();const auto precision=std::cout.precision();
    std::cout<<std::fixed<<std::setprecision(9);
    std::cout<<"[FDM_FUNCTION_HEADER] scope,function,variant,timestep,parent,calls,protocol_ms,wall_ms,key_read_ms,tx_B,rx_B,send_calls,recv_calls,elements"<<std::endl;
    for (const auto &[key,s]:function_costs) {
        const auto &[scope,name,variant,step,parent]=key;
        std::cout<<"[FDM_FUNCTION] "<<scope<<","<<name<<","<<variant<<","<<step<<","<<parent
                 <<","<<s.calls<<","<<(s.wall_ms-double(s.key_ms))<<","<<s.wall_ms<<","<<s.key_ms
                 <<","<<s.tx<<","<<s.rx<<","<<s.send_calls<<","<<s.recv_calls<<","<<s.elements<<std::endl;
    }
    std::cout<<"[FDM_FUNCTION_TOTAL] protocol_ms="<<g_total_eval_profile.time_ms
             <<" tx_B="<<(peer->bytesSent()-function_begin_tx)
             <<" rx_B="<<(peer->bytesReceived()-function_begin_rx)
             <<" send_calls="<<(peer->roundsSent()-function_begin_sends)
             <<" recv_calls="<<(peer->roundsReceived()-function_begin_receives)
             <<" key_read_ms="<<(current_key_read_ms()-function_begin_key)<<std::endl;
    function_profile_enabled=false;
    std::cout.flags(flags);std::cout.precision(precision);
}
