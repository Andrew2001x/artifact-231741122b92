#include <map>

struct StudyTable {
    std::vector<double> knots;
    std::vector<std::vector<double>> coefficients;
};
static const std::map<std::string, StudyTable> study_tables = {
#include "tables.inc"
};
static bool study_matched_norm = false;
static u64 study_norm_groups = 8;
static double study_norm_epsilon = 1e-6;
static bool study_correct_norm_scale = false;
static const StudyTable *study_norm_table = nullptr;

static u64 study_q(double v) {
    return static_cast<u64>(static_cast<int64_t>(std::llround(std::ldexp(v, f))));
}

// Coefficients are public. Threshold bits and the selected coefficients stay shared.
static AuthShare study_table(const AuthShare &x, const StudyTable &tab) {
    std::vector<PackedCmpCut> cuts;
    for (double knot : tab.knots) cuts.push_back({knot, false});
    auto ge = cmp_public_multi_packed(x, cuts);
    const auto &rows = tab.coefficients;
    auto column = [&](size_t j) {
        auto value = make_public_raw(x.share.size(), study_q(rows.front()[j]));
        for (size_t i = 0; i < ge.size(); ++i) {
            u64 delta = study_q(rows[i + 1][j]) - study_q(rows[i][j]);
            if (delta) value = auth_add(value, auth_mul_const(ge[i], delta));
        }
        return value;
    };
    if (rows.front().size() == 1) return column(0);
    if (rows.front().size() == 2)
        return auth_add(column(0), mul_qf(x, column(1)));
    always_assert(rows.front().size() == 5);
    auto u = mul_qf(auth_sub(x, column(0)), column(1));
    return auth_add(column(2), mul_qf(u, auth_add(column(3), mul_qf(u, column(4)))));
}
