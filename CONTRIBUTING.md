# Contributing

## Before opening a pull request

1. Create a branch from `main` and keep each change focused.
2. Do not commit virtual environments, generated outputs, local model caches,
   private images, videos, or credentials.
3. Preserve the public recognition functions used by the GUI:
   `recognize_plate`, `recognize_plate_with_box`, and, where available,
   `recognize_plate_video`.
4. Run the verification commands below.

```bash
python -m compileall -q .
python -m unittest discover -s tests -v
```

When changing a recognition backend, manually test at least one supplied image
through the GUI and state the operating system, Python version, and backend in
the pull request description.
