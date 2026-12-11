#include "ddpm-instrumented.inc"
#include "operators.hpp"
#ifdef FDM_MATCHED
#include "matched.hpp"
#endif

int main(int argc, char **argv) {
    if (find_arg(argc, argv, "--op") >= 0) return study_micro(argc, argv);
#ifdef FDM_MATCHED
    if (find_arg(argc, argv, "--matched") >= 0) return study_matched(argc, argv);
#endif
    return released_ddpm_main(argc, argv);
}
