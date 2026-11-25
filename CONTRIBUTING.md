# Contributing

## Reporting issues

Open an issue on GitHub describing what you expected, what happened, and how to
reproduce it (ROS distribution, commit, launch command, relevant logs).

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Make your change, keeping it focused.
3. Install the hooks with `pre-commit install` and make sure `pre-commit run
   --all-files` passes.
4. Make sure the tests pass: `uv run pytest` in `training/` for the Python
   side and `colcon test --packages-select andino_rl_nav2_controller
   andino_rl_controller_bringup` inside the dev container (`docker compose -f
   docker/compose.yaml run --rm dev`) for the ROS packages.
5. CI runs the same checks (pre-commit, the ROS build and tests in the dev image, and the
   training tests) on every pull request. If you change the observation, costmap or path
   processing in `training/`, regenerate the parity fixtures with `uv run python
   tools/make_parity_fixtures.py` and commit them.
6. Open a pull request describing the change and its motivation.

## License

This project is licensed under BSD-3-Clause. By contributing you agree that
your contributions are licensed under the same terms (inbound = outbound).
Source files start with a copyright line and an SPDX identifier. The Nav2-derived files in
`andino_rl_controller_bringup/config/` keep their upstream Apache-2.0 identifier. Changes to the vendored `andino_mujoco_description/`
and `mujoco_vendor/` packages stay Apache-2.0 and must be recorded in that package's "Changes from
upstream" README section.

## Maintainers

- Francisco Vazquez <francisco.vazquez@ekumenlabs.com>
- Lucas Chiesa <lucas@ekumenlabs.com>
