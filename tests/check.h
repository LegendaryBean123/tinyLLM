#pragma once

#include <cstdio>

// Unlike assert, CHECK also works in Release builds.
inline int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__,      \
                         __LINE__, #cond);                                   \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

// Return this from main.
inline int test_result() { return g_failures == 0 ? 0 : 1; }
