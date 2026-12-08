// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

#include <type_traits>

namespace dace {

/// Checks if ``t`` is equal to any of ``ts``.
///
/// @tparam T Type of ``t``
/// @tparam Ts Type pack of the types to compare to.
template <class T, class... Ts>
static constexpr bool one_of(const T&& t, const Ts&&... ts) {
  return ((t == ts) || ...);
}

}  // namespace dace
