#include "presn_v5_2/presn.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace presn_v5_2 {

namespace {

struct GridBracket {
    std::size_t i0 = 0;
    std::size_t i1 = 0;
    double frac = 0.0;
};

GridBracket locate_bracket(const std::vector<double>& axis, double x) {
    if (axis.empty()) {
        throw std::runtime_error("Interpolation axis is empty");
    }
    if (axis.size() == 1) {
        return {0, 0, 0.0};
    }
    const double xc = clip(x, axis.front(), axis.back());
    auto it = std::upper_bound(axis.begin(), axis.end(), xc);
    if (it == axis.begin()) {
        return {0, 1, 0.0};
    }
    if (it == axis.end()) {
        return {axis.size() - 2, axis.size() - 1, 1.0};
    }
    const std::size_t hi = static_cast<std::size_t>(it - axis.begin());
    const std::size_t lo = hi - 1;
    const double denom = std::max(axis[hi] - axis[lo], 1.0e-99);
    return {lo, hi, (xc - axis[lo]) / denom};
}

std::size_t find_exact_index(const std::vector<double>& axis, double value) {
    auto it = std::lower_bound(axis.begin(), axis.end(), value);
    if (it != axis.end() && std::abs(*it - value) < 1.0e-12) {
        return static_cast<std::size_t>(it - axis.begin());
    }
    if (it != axis.begin()) {
        --it;
        if (std::abs(*it - value) < 1.0e-12) {
            return static_cast<std::size_t>(it - axis.begin());
        }
    }
    throw std::runtime_error("Failed to locate exact axis value");
}

double lookup_entry(
    const std::vector<double>& x_axis,
    const std::vector<double>& y_axis,
    const std::vector<double>& flat,
    std::size_t rows,
    std::size_t cols,
    double x,
    double y
) {
    if (rows == 0 || cols == 0) {
        return 0.0;
    }
    const GridBracket bx = locate_bracket(x_axis, x);
    const GridBracket by = locate_bracket(y_axis, y);
    auto idx = [cols](std::size_t ix, std::size_t iy) {
        return ix * cols + iy;
    };
    const double v00 = flat[idx(bx.i0, by.i0)];
    const double v01 = flat[idx(bx.i0, by.i1)];
    const double v10 = flat[idx(bx.i1, by.i0)];
    const double v11 = flat[idx(bx.i1, by.i1)];
    const double vx0 = v00 * (1.0 - bx.frac) + v10 * bx.frac;
    const double vx1 = v01 * (1.0 - bx.frac) + v11 * bx.frac;
    return vx0 * (1.0 - by.frac) + vx1 * by.frac;
}

std::vector<double> parse_double_list(const std::string& text) {
    std::vector<double> values;
    std::stringstream ss(text);
    std::string part;
    while (std::getline(ss, part, ',')) {
        const std::string t = trim(part);
        if (!t.empty()) {
            values.push_back(std::stod(t));
        }
    }
    return values;
}

std::vector<std::string> split_semicolon(const std::string& text) {
    std::vector<std::string> parts;
    std::stringstream ss(text);
    std::string part;
    while (std::getline(ss, part, ';')) {
        part = trim(part);
        if (!part.empty()) {
            parts.push_back(part);
        }
    }
    return parts;
}

}  // namespace

void MesaEOSZoneTable::load(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open EOS CSV: " + path);
    }
    std::string line;
    std::getline(in, line);

    std::vector<EosRecord> records;
    std::set<double> rho_set;
    std::set<double> temp_set;
    std::set<double> xsi_set;
    std::set<double> ye_set;

    while (std::getline(in, line)) {
        if (trim(line).empty()) {
            continue;
        }
        const auto cols = split_csv(line);
        if (cols.size() != 10) {
            continue;
        }
        EosRecord rec{
            std::stod(cols[0]),
            std::stod(cols[1]),
            std::stod(cols[2]),
            std::stod(cols[3]),
            std::stod(cols[4]),
            std::stod(cols[5]),
            std::stod(cols[6]),
            std::stod(cols[7]),
            std::stod(cols[8]),
            std::stod(cols[9]),
        };
        records.push_back(rec);
        rho_set.insert(rec.logRho);
        temp_set.insert(rec.logT);
        xsi_set.insert(rec.Xsi);
        ye_set.insert(rec.Ye);
    }

    logRho_.assign(rho_set.begin(), rho_set.end());
    logT_.assign(temp_set.begin(), temp_set.end());
    xsi_.assign(xsi_set.begin(), xsi_set.end());
    ye_.assign(ye_set.begin(), ye_set.end());

    const std::size_t total = logRho_.size() * logT_.size() * xsi_.size() * ye_.size();
    lnPgas_.assign(total, 0.0);
    lnE_.assign(total, 0.0);
    lnS_.assign(total, 0.0);
    cv_.assign(total, 0.0);
    gamma1_.assign(total, 0.0);
    eta_.assign(total, 0.0);

    for (const EosRecord& rec : records) {
        const std::size_t ir = find_exact_index(logRho_, rec.logRho);
        const std::size_t it = find_exact_index(logT_, rec.logT);
        const std::size_t ix = find_exact_index(xsi_, rec.Xsi);
        const std::size_t iy = find_exact_index(ye_, rec.Ye);
        const std::size_t idx = flatten(ir, it, ix, iy);
        lnPgas_[idx] = rec.lnPgas;
        lnE_[idx] = rec.lnE;
        lnS_[idx] = rec.lnS;
        cv_[idx] = rec.Cv;
        gamma1_[idx] = rec.gamma1;
        eta_[idx] = rec.eta;
    }
}

EosQuery MesaEOSZoneTable::query(double logRho_q, double logT_q, double Xsi_q, double Ye_q) const {
    return {
        interp_field(lnPgas_, logRho_q, logT_q, Xsi_q, Ye_q),
        interp_field(lnE_, logRho_q, logT_q, Xsi_q, Ye_q),
        interp_field(lnS_, logRho_q, logT_q, Xsi_q, Ye_q),
        interp_field(cv_, logRho_q, logT_q, Xsi_q, Ye_q),
        interp_field(gamma1_, logRho_q, logT_q, Xsi_q, Ye_q),
        interp_field(eta_, logRho_q, logT_q, Xsi_q, Ye_q),
    };
}

double MesaEOSZoneTable::invert_logT_from_entropy(
    double logRho_q,
    double lnS_target,
    double Xsi_q,
    double Ye_q,
    double logT_hint
) const {
    const double logRho_c = clip(logRho_q, logRho_.front(), logRho_.back());
    const double xsi_c = clip(Xsi_q, xsi_.front(), xsi_.back());
    const double ye_c = clip(Ye_q, ye_.front(), ye_.back());

    auto entropy_residual = [&](double logT) {
        return query(logRho_c, logT, xsi_c, ye_c).lnS - lnS_target;
    };

    double lo = logT_.front();
    double hi = logT_.back();
    double flo = entropy_residual(lo);
    double fhi = entropy_residual(hi);

    if (std::abs(flo) < 1.0e-12) {
        return lo;
    }
    if (std::abs(fhi) < 1.0e-12) {
        return hi;
    }

    if (flo * fhi > 0.0) {
        double best_logT = logT_.front();
        double best_err = std::numeric_limits<double>::infinity();
        for (double logT : logT_) {
            const double err = std::abs(entropy_residual(logT));
            if (err < best_err) {
                best_err = err;
                best_logT = logT;
            }
        }
        if (std::isfinite(logT_hint)) {
            const double hinted = clip(logT_hint, lo, hi);
            const double hinted_err = std::abs(entropy_residual(hinted));
            if (hinted_err <= best_err) {
                return hinted;
            }
        }
        return best_logT;
    }

    if (std::isfinite(logT_hint)) {
        const double hinted = clip(logT_hint, lo, hi);
        const double fh = entropy_residual(hinted);
        if (std::abs(fh) < 1.0e-12) {
            return hinted;
        }
        if (flo * fh <= 0.0) {
            hi = hinted;
            fhi = fh;
        } else if (fh * fhi <= 0.0) {
            lo = hinted;
            flo = fh;
        }
    }

    for (int iter = 0; iter < 56; ++iter) {
        const double mid = 0.5 * (lo + hi);
        const double fm = entropy_residual(mid);
        if (std::abs(fm) < 1.0e-10) {
            return mid;
        }
        if (flo * fm <= 0.0) {
            hi = mid;
            fhi = fm;
        } else {
            lo = mid;
            flo = fm;
        }
    }
    return 0.5 * (lo + hi);
}

std::size_t MesaEOSZoneTable::flatten(std::size_t ir, std::size_t it, std::size_t ix, std::size_t iy) const {
    return (((ir * logT_.size()) + it) * xsi_.size() + ix) * ye_.size() + iy;
}

double MesaEOSZoneTable::interp_field(
    const std::vector<double>& field,
    double logRho_q,
    double logT_q,
    double Xsi_q,
    double Ye_q
) const {
    const GridBracket br = locate_bracket(logRho_, logRho_q);
    const GridBracket bt = locate_bracket(logT_, logT_q);
    const GridBracket bx = locate_bracket(xsi_, Xsi_q);
    const GridBracket by = locate_bracket(ye_, Ye_q);
    double accum = 0.0;
    for (int ar = 0; ar < 2; ++ar) {
        for (int at = 0; at < 2; ++at) {
            for (int ax = 0; ax < 2; ++ax) {
                for (int ay = 0; ay < 2; ++ay) {
                    const std::size_t ir = ar == 0 ? br.i0 : br.i1;
                    const std::size_t it = at == 0 ? bt.i0 : bt.i1;
                    const std::size_t ix = ax == 0 ? bx.i0 : bx.i1;
                    const std::size_t iy = ay == 0 ? by.i0 : by.i1;
                    const double wr = ar == 0 ? 1.0 - br.frac : br.frac;
                    const double wt = at == 0 ? 1.0 - bt.frac : bt.frac;
                    const double wx = ax == 0 ? 1.0 - bx.frac : bx.frac;
                    const double wy = ay == 0 ? 1.0 - by.frac : by.frac;
                    accum += wr * wt * wx * wy * field[flatten(ir, it, ix, iy)];
                }
            }
        }
    }
    return accum;
}

void MesaEOSLookup::load(const Params& p) {
    core_.load(p.eos_core_table_path);
    burn_.load(p.eos_burn_table_path);
}

EosQuery MesaEOSLookup::query(
    const std::string& zone,
    double logRho_q,
    double logT_q,
    double Xsi_q,
    double Ye_q
) const {
    if (zone == "core") {
        return core_.query(logRho_q, logT_q, Xsi_q, Ye_q);
    }
    return burn_.query(logRho_q, logT_q, Xsi_q, Ye_q);
}

double MesaEOSLookup::invert_logT_from_entropy(
    const std::string& zone,
    double logRho_q,
    double lnS_target,
    double Xsi_q,
    double Ye_q,
    double logT_hint
) const {
    if (zone == "core") {
        return core_.invert_logT_from_entropy(logRho_q, lnS_target, Xsi_q, Ye_q, logT_hint);
    }
    return burn_.invert_logT_from_entropy(logRho_q, lnS_target, Xsi_q, Ye_q, logT_hint);
}

void MesaWeakRateLookup::load(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open weak table asset: " + path);
    }
    std::string line;
    WeakReactionTable current;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        const std::string text = trim(line);
        if (text.empty() || text.front() == '#') {
            continue;
        }
        if (text == "[reaction]") {
            current = WeakReactionTable{};
            continue;
        }
        if (text == "[/reaction]") {
            reactions_[current.forward_name] = current;
            continue;
        }
        const std::size_t eq_pos = text.find('=');
        if (eq_pos == std::string::npos) {
            continue;
        }
        const std::string key = trim(text.substr(0, eq_pos));
        const std::string value = trim(text.substr(eq_pos + 1));
        if (key == "key") {
            current.key = value;
        } else if (key == "forward_name") {
            current.forward_name = value;
        } else if (key == "reverse_name") {
            current.reverse_name = value;
        } else if (key == "t9_grid") {
            current.t9_grid = parse_double_list(value);
        } else if (key == "lYeRho") {
            current.lYeRho = parse_double_list(value);
        } else if (key.size() > 5 && key.substr(key.size() - 5) == "_rows") {
            current.rows = static_cast<std::size_t>(std::stoul(value));
        } else if (key.size() > 5 && key.substr(key.size() - 5) == "_cols") {
            current.cols = static_cast<std::size_t>(std::stoul(value));
        } else {
            try {
                auto& field = current.fields[key];
                const std::vector<double> row = parse_double_list(value);
                field.insert(field.end(), row.begin(), row.end());
            } catch (const std::exception&) {
                throw std::runtime_error("Failed to parse weak table line " + std::to_string(line_no) + ": " + line);
            }
        }
    }
}

WeakQuery MesaWeakRateLookup::query(const std::string& forward_name, double rho_q, double Ye_q, double T_q) const {
    auto it = reactions_.find(forward_name);
    if (it == reactions_.end()) {
        throw std::runtime_error("Missing weak reaction: " + forward_name);
    }
    const WeakReactionTable& table = it->second;
    const double lYeRho = std::log10(std::max(rho_q * Ye_q, 1.0e-99));
    const double T9 = std::max(T_q, 1.0e6) / 1.0e9;
    const double lbeta_plus = interp2(table, "lbeta+", lYeRho, T9);
    const double leps_minus = interp2(table, "leps-", lYeRho, T9);
    const double lnu = interp2(table, "lnu", lYeRho, T9);
    const double lbeta_minus = interp2(table, "lbeta-", lYeRho, T9);
    const double leps_plus = interp2(table, "leps+", lYeRho, T9);
    const double lnubar = interp2(table, "lnubar", lYeRho, T9);
    return {
        std::pow(10.0, lbeta_plus) + std::pow(10.0, leps_minus),
        std::pow(10.0, lbeta_minus) + std::pow(10.0, leps_plus),
        std::pow(10.0, lnu),
        std::pow(10.0, lnubar),
    };
}

double MesaWeakRateLookup::interp2(const WeakReactionTable& table, const std::string& field_name, double x, double y) {
    auto it = table.fields.find(field_name);
    if (it == table.fields.end()) {
        throw std::runtime_error("Missing weak field: " + field_name);
    }
    return lookup_entry(table.lYeRho, table.t9_grid, it->second, table.rows, table.cols, x, y);
}

void ReaclibRateLibrary::load(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open ReacLib CSV: " + path);
    }
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        if (trim(line).empty()) {
            continue;
        }
        const auto cols = split_csv(line);
        if (cols.size() != 11) {
            continue;
        }
        Entry entry;
        entry.reactants = split_semicolon(cols[1]);
        entry.products = split_semicolon(cols[2]);
        for (int i = 0; i < 7; ++i) {
            entry.coeffs.push_back(std::stod(cols[4 + i]));
        }
        entries_.push_back(std::move(entry));
    }
}

double ReaclibRateLibrary::rate(
    const std::vector<std::string>& reactants,
    const std::vector<std::string>& products,
    double T9
) const {
    auto same_species = [](const std::vector<std::string>& a, const std::vector<std::string>& b) {
        if (a.size() != b.size()) {
            return false;
        }
        std::multiset<std::string> sa(a.begin(), a.end());
        std::multiset<std::string> sb(b.begin(), b.end());
        return sa == sb;
    };

    for (const Entry& entry : entries_) {
        if (!same_species(entry.reactants, reactants) || !same_species(entry.products, products)) {
            continue;
        }
        const double Tc = std::max(T9, 1.0e-6);
        const double T913 = std::cbrt(Tc);
        const double T953 = std::pow(Tc, 5.0 / 3.0);
        const double lnT9 = std::log(Tc);
        const std::vector<double>& a = entry.coeffs;
        const double expo =
            a[0] +
            a[1] / Tc +
            a[2] / std::max(T913, 1.0e-30) +
            a[3] * T913 +
            a[4] * Tc +
            a[5] * T953 +
            a[6] * lnT9;
        return std::exp(expo);
    }
    return 1.0e-99;
}

}  // namespace presn_v5_2
