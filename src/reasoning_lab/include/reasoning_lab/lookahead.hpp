#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace reasoning_lab {

inline constexpr std::string_view decide(bool localized, std::optional<bool> blocked) {
    if (!localized) return "relocalize";
    if (!blocked.has_value()) return "observe";
    return *blocked ? "replan" : "continue";
}

struct Costs {
    double replan;
    std::optional<double> hold;
};

// Conditional survival of a discrete, uniform blockage duration. Each
// remaining tick offers another decision if the lane is still blocked.
inline Costs costs(int waited, int horizon, int detour) {
    constexpr std::array durations{1, 2, 4, 8, 12};
    if (waited < 0 || horizon < 0 || horizon > durations.back() || detour < 1 || detour > 60)
        throw std::invalid_argument("Invalid wait, horizon or detour");

    Costs result{static_cast<double>(detour), std::nullopt};
    double best = result.replan;
    for (int age = horizon - 1; age >= waited; --age) {
        int possible = 0, persists = 0;
        for (int duration : durations) {
            possible += duration > age;
            persists += duration > age + 1;
        }
        result.hold = 1 + best * persists / possible;
        best = std::min(result.replan, *result.hold);
    }
    return result;
}

}  // namespace reasoning_lab
