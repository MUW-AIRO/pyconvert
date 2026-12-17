"""RT visualizer package."""


def launch_viewer(*args, **kwargs):
    """Launch the RT visualizer window.

    Delegates to :func:`pyconvert.visualizer.app.launch_viewer`.
    """
    from pyconvert.visualizer.app import launch_viewer as _launch

    return _launch(*args, **kwargs)


__all__ = ["launch_viewer"]
