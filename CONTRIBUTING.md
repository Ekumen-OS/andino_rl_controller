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
   side and `colcon test` inside the dev container (`docker compose -f
   docker/compose.yaml run --rm dev`) for the ROS packages.
5. Open a pull request describing the change and its motivation.

## License

This project is licensed under BSD-3-Clause. By contributing you agree that
your contributions are licensed under the same terms (inbound = outbound).
Source files start with an SPDX identifier and a copyright line.

## Maintainers

- Francisco Vazquez <francisco.vazquez@ekumenlabs.com>
- Lucas Chiesa <lucas@ekumenlabs.com>
