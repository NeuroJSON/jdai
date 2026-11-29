# Ryu in jdai

- Source: https://github.com/ulfjack/ryu, commit 4c0618b0e44f7ef027ebae05d2cc7812048f7c8f (2026-02-09),
  files `ryu/d2s.c`, `f2s.c`, `ryu.h`, `common.h`, `d2s_full_table.h`, `d2s_small_table.h`,
  `d2s_intrinsics.h`, `digit_table.h`, `f2s_full_table.h`, `f2s_intrinsics.h`; unmodified, kept in `ryu/` as the sources include them.
- Author: Ulf Adams. License: Apache-2.0 or BSL-1.0, at the user's option (`LICENSE-Apache2`, `LICENSE-Boost`).
- Used by jdai's JSON writer (`src/json.cpp`) for the shortest decimal digits of doubles and singles.
