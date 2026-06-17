import napari
import zarr
import torch
import numpy as np
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QPushButton, QTreeWidget, 
    QTreeWidgetItem, QFileDialog, QLabel
)
from cellstream_io import load_zarr, TorchZarrStore

class ZarrExplorerWidget(QWidget):
    def __init__(self, viewer: napari.Viewer):
        super().__init__()
        self.viewer = viewer
        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        self.btn_open = QPushButton("Open Zarr Store")
        self.btn_open.clicked.connect(self._on_open_clicked)
        self.layout.addWidget(self.btn_open)

        self.label_path = QLabel("No store loaded")
        self.layout.addWidget(self.label_path)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabel("Zarr Hierarchy")
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.layout.addWidget(self.tree)

        self.btn_add = QPushButton("Add Selected to Viewer")
        self.btn_add.clicked.connect(self._on_add_clicked)
        self.layout.addWidget(self.btn_add)

        self.current_store = None

    def _on_open_clicked(self):
        path = QFileDialog.getExistingDirectory(self, "Select Zarr Store")
        if path:
            self.load_path(path)

    def load_path(self, path):
        try:
            self.current_store = load_zarr(path)
            self.label_path.setText(f"Store: {path}")
            self.tree.clear()
            self._populate_tree(self.tree.invisibleRootItem(), self.current_store)
        except Exception as e:
            self.label_path.setText(f"Error: {str(e)}")

    def _populate_tree(self, parent_item, store, parent_key=""):
        for key in store.keys():
            item = QTreeWidgetItem([key])
            full_key = f"{parent_key}/{key}" if parent_key else key
            item.setData(0, 1, full_key) # Store full path in data
            parent_item.addChild(item)
            
            val = store[key]
            if isinstance(val, TorchZarrStore):
                self._populate_tree(item, val, full_key)
            else:
                # It's a leaf (tensor/array)
                shape_str = f" {tuple(val.shape)}"
                item.setText(0, f"{key} {shape_str}")
                item.setData(0, 2, "leaf")

    def _on_item_double_clicked(self, item, column):
        if item.data(0, 2) == "leaf":
            self._add_item_to_viewer(item)

    def _on_add_clicked(self):
        item = self.tree.currentItem()
        if item and item.data(0, 2) == "leaf":
            self._add_item_to_viewer(item)

    def _add_item_to_viewer(self, item):
        full_key = item.data(0, 1)
        # We need to traverse the store to get the data
        parts = full_key.split('/')
        data = self.current_store
        for p in parts:
            data = data[p]
        
        name = parts[-1]
        
        # Convert torch tensor to numpy for napari if needed, 
        # though napari often handles torch tensors.
        # TorchZarrStore already returns torch tensors.
        
        if data.dtype == torch.int64 or data.dtype == torch.int32:
            self.viewer.add_labels(data.numpy(), name=name)
        else:
            # Assume image for floats/others
            self.viewer.add_image(data.numpy(), name=name)

if __name__ == "__main__":
    viewer = napari.Viewer()
    widget = ZarrExplorerWidget(viewer)
    viewer.window.add_dock_widget(widget, name="Zarr Explorer")
    napari.run()
