#include <reasoning_lab/lookahead.hpp>
#include <cassert>

int main() {
    using namespace reasoning_lab;
    static_assert(decide(true, std::nullopt) == "observe");
    static_assert(decide(false, true) == "relocalize");
    static_assert(decide(true, false) == "continue");
    static_assert(decide(true, true) == "replan");
    auto initial = costs(0, 11, 5);
    assert(initial.replan == 5 && initial.hold == 4.8);
    assert(!costs(11, 11, 5).hold);
}
