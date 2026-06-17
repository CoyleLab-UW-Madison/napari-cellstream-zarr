from .widgets import ZarrExplorerWidget

def make_explorer(napari_viewer=None):
    if napari_viewer is None:
        import napari
        napari_viewer = napari.current_viewer()
    return ZarrExplorerWidget(napari_viewer)
