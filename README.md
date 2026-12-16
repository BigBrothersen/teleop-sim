# teleop-sim

A simulation of a teleoperated two-link robot arm in C++17. Work in progress: the build and the
test harness are in place, and the scenarios are not implemented yet.

## Build and test

```sh
cmake -B build && cmake --build build && ctest --test-dir build --output-on-failure
```

With sanitizers, each in its own build folder:

```sh
cmake -B build-asan -DSANITIZE=address,undefined && cmake --build build-asan && ctest --test-dir build-asan --output-on-failure
cmake -B build-tsan -DSANITIZE=thread && cmake --build build-tsan && ctest --test-dir build-tsan --output-on-failure
```
