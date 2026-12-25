# teleop-sim

A C++17 simulation of a teleoperated robot arm: a surgeon's hand motion drives a planar arm with two joints, 1,000 times per second. The hand shakes, targets can leave the arm's reach, and sensors and timing can fail, so the controller has to filter the motion and respond safely to each fault.

**This is a simulation, not hardware.** I built it while preparing for a robotics control role. The arm, the hand and the faults are all simulated. The control loop, the threads and the timing measurements are real, and run on desktop Linux.

## Architecture

```
 CONTROL THREAD, 1 kHz                                          LOGGER THREAD

 surgeon hand (simulated)
   -> scale 3:1 and tremor filter
   -> workspace check
   -> inverse kinematics
   -> joint speed limit
   -> PID and torque limit
   -> arm (simulated)
   -> one log record per cycle  ----  lock-free queue  ---->  CSV file
```

- **Why two threads:** writing to a file can block for longer than the 1 ms a cycle has. The control thread only pushes a record into a single-producer, single-consumer queue. If the queue is full, the record is dropped and counted, so the arm never waits for the log.
- **No memory allocation in the control loop:** everything is sized at startup, and a test counts allocations and expects zero.
- **One pipeline, two drivers:** the same control code runs in simulated time, where results are repeatable, and on the real 1 kHz loop.
- **Faults stay outside the control code:** they are injected by wrappers around the simulated arm and hand, or by the loop's timing.

A state machine decides what the arm may do:

| State | Meaning |
| --- | --- |
| Ready | Holding position, waiting for the surgeon to engage |
| Following | Tracking the hand |
| Holding | Command frozen; continues by itself when the problem clears |
| SafeHold | Stopped after a serious fault; needs a manual reset |

## Build and test

Needs CMake 3.20 or newer and a C++17 compiler. The plots need Python 3 with `matplotlib` and `numpy`.

```sh
cmake -B build && cmake --build build && ctest --test-dir build --output-on-failure
```

With sanitizers, each in its own build folder:

```sh
cmake -B build-asan -DSANITIZE=address,undefined && cmake --build build-asan && ctest --test-dir build-asan --output-on-failure
cmake -B build-tsan -DSANITIZE=thread && cmake --build build-tsan && ctest --test-dir build-tsan --output-on-failure
```

## Run

The scenarios are `nominal`, `unreachable`, `nan` and `stall`.

```sh
./build/teleop_sim --scenario nominal           # simulated time, finishes at once
./build/teleop_sim --scenario nominal --real    # real 1 kHz loop, takes 10 seconds
python3 tools/plot_run.py logs/nominal_real.csv --out plots/
```

Logs go to `logs/<scenario>.csv`, or `logs/<scenario>_real.csv` with `--real`. To build, run all four scenarios on the real loop and plot them:

```sh
sh run_real_scenario.sh
```

## Fault scenarios

| Scenario | What goes wrong | Response |
| --- | --- | --- |
| `nominal` | Nothing | Follows the hand throughout |
| `unreachable` | The hand drifts until the target leaves the workspace, at about 4 s | Holding, then Following again when the target returns, with joint speed limited to 3 rad/s |
| `nan` | The joint 2 sensor returns NaN for 2 cycles at 3 s, then for 10 cycles at 6 s | 2 cycles: Holding, then recovers. 10 cycles: SafeHold with brakes on from the 4th bad reading |
| `stall` | The loop misses 9 cycles at 5 s | SafeHold on the next cycle, with no torque spike |

## Results

Tracking error in the `nominal` run, RMS after the first second:

| Measured against | Error |
| --- | --- |
| The path the surgeon intended, without tremor | 1.585 mm |
| The filtered target the controller was given | 0.159 mm |

Most of the first number is the tremor filter's delay of about 50 ms: the tip follows the right path, slightly late.

![Hand path with tremor, and the smooth path of the instrument tip](docs/nominal_real_path.png)

*The scaled hand path shakes; the instrument tip does not.*

![Tracking error during the sensor fault scenario](docs/nan_real_error.png)

*Two bad readings barely matter. Ten put the arm in SafeHold; the error then grows because the hand keeps moving while the arm stays still.*

Timing of one `nominal` run on the real loop (Intel i7-12700F, desktop Linux, 10,000 cycles, none missed):

| | 99% of cycles under | Worst |
| --- | --- | --- |
| Wake-up lateness | 75.3 µs | 443.3 µs |
| Time per control step | 10.0 µs | 74.1 µs |

Timing varies between runs: a repeat had a worst wake-up of 2.2 ms and missed 2 cycles, which the arm rode through without leaving Following.

All 87 tests pass, with no errors from the address, undefined-behaviour or thread sanitizers.

## Limitations and next steps

- **Two joints in a plane.** A surgical arm needs 3D kinematics with at least six degrees of freedom.
- **Simplified joints.** Each has inertia, friction and a constant load. There is no gravity that changes with pose, no coupling between joints and no flexibility.
- **Desktop Linux is not a real-time system.** An occasional missed cycle is normal. On a heavily loaded machine the loop missed enough cycles to enter SafeHold, which is the intended response.
- **Software safety only.** Nothing outside the program would stop the arm if the program itself crashed.

On a real robot, the next steps would be 3D kinematics, a real-time kernel and thread priority, EtherCAT drives behind the same arm interface, a hardware watchdog, and hardware-in-the-loop tests.
