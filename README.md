# andino_rl_controller

A Nav2 local controller plugin for the Andino differential-drive robot that
drives with a reinforcement-learning policy. The policy is a small CNN that
consumes a local costmap patch together with path-following state, and is
trained in MuJoCo and exported for CPU inference inside the Nav2 controller
server.

Status: pre-release

## Authors

Tomas Lorente, Francisco Vazquez, Lucas Chiesa, Javier Balloffet.

## License

BSD-3-Clause. See [LICENSE](LICENSE).
