#include <reasoning_lab/lookahead.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_native, m) {
    m.def("decide", &reasoning_lab::decide, py::arg("localized"), py::arg("blocked"));
    m.def("costs", [](int waited, int horizon, int detour) {
        const auto costs = reasoning_lab::costs(waited, horizon, detour);
        // DecisionAgent resolves ties in insertion order.
        py::dict result;
        result["replan"] = costs.replan;
        if (costs.hold) result["hold"] = *costs.hold;
        return result;
    }, py::arg("waited"), py::arg("horizon"), py::arg("detour"));
}
