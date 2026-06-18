import napari
import zarr
import torch
import numpy as np
from qtpy.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QTreeWidget, 
    QTreeWidgetItem, QFileDialog, QLabel, QHeaderView, QMenu
)
from qtpy.QtCore import Qt
from .io import load_zarr, TorchZarrStore

class ZarrExplorerWidget(QWidget):
    def __init__(self, viewer: napari.Viewer):
        super().__init__()
        self.viewer = viewer
        self.layout = QVBoxLayout()
        self.layout.setContentsMargins(2, 2, 2, 2)
        self.layout.setSpacing(5)
        self.setLayout(self.layout)

        # UI Controls
        self.btn_open = QPushButton("Open Zarr Store")
        self.btn_open.setToolTip("Open a Zarr directory or zipped Zarr file")
        
        # Add a menu to allow explicit selection of folder or zip file
        self.open_menu = QMenu(self)
        self.open_menu.addAction("Open Folder...", self._on_open_folder_clicked)
        self.open_menu.addAction("Open Zip File...", self._on_open_zip_clicked)
        self.btn_open.setMenu(self.open_menu)
        
        self.layout.addWidget(self.btn_open)

        self.label_path = QLabel("No store loaded")
        self.label_path.setWordWrap(True)
        self.label_path.setStyleSheet("font-size: 10px; color: #888;")
        self.layout.addWidget(self.label_path)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Key", "Shape", "Dtype"])
        self.tree.setSelectionMode(QTreeWidget.ExtendedSelection)
        
        
        header = self.tree.header()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.layout.addWidget(self.tree)

        self.btn_add = QPushButton("Add Selected to Viewer")
        self.btn_add.clicked.connect(self._on_add_clicked)
        self.layout.addWidget(self.btn_add)

        self.current_store = None
        
        
        self.setMinimumWidth(150)

    def _on_open_folder_clicked(self):
        path = QFileDialog.getExistingDirectory(self, "Select Zarr Store Directory")
        if path:
            self.load_path(path)

    def _on_open_zip_clicked(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Zarr Zip File", "", "Zip Files (*.zip);;All Files (*)"
        )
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
        # store is a TorchZarrStore
        for key in store.keys():
            
            
            underlying = store._z[key] if isinstance(store._z, zarr.hierarchy.Group) else store._z
            
            full_key = f"{parent_key}/{key}" if parent_key else key
            
            if isinstance(underlying, zarr.hierarchy.Group):
                item = QTreeWidgetItem([key, "", "Group"])
                item.setData(0, Qt.UserRole, full_key)
                item.setData(0, Qt.UserRole + 1, "group")
                parent_item.addChild(item)
                # Recurse
                self._populate_tree(item, store[key], full_key)
            else:
                # It's an array/leaf
                shape = str(underlying.shape)
                dtype = str(underlying.dtype)
                item = QTreeWidgetItem([key, shape, dtype])
                item.setData(0, Qt.UserRole, full_key)
                item.setData(0, Qt.UserRole + 1, "leaf")
                parent_item.addChild(item)

    def _on_item_double_clicked(self, item, column):
        if item.data(0, Qt.UserRole + 1) == "leaf":
            self._add_items_to_viewer([item])

    def _on_add_clicked(self):
        items = self.tree.selectedItems()
        leaf_items = [i for i in items if i.data(0, Qt.UserRole + 1) == "leaf"]
        if leaf_items:
            self._add_items_to_viewer(leaf_items)

    def _add_items_to_viewer(self, items):
        for item in items:
            full_key = item.data(0, Qt.UserRole)
            parts = full_key.split('/')
            
            
            data_node = self.current_store
            for p in parts:
                data_node = data_node[p]
            
            
            name = full_key.replace('/', ':')
            
            # Check dtype for Labels vs Image
            if data_node.dtype in [torch.int64, torch.int32, torch.int16, torch.uint8]:
                self.viewer.add_labels(data_node.numpy(), name=name)
            else:
                self.viewer.add_image(data_node.numpy(), name=name)

def create_zarr_explorer():
    import napari
    viewer = napari.current_viewer()
    return ZarrExplorerWidget(viewer)

if __name__ == "__main__":
    viewer = napari.Viewer()
    widget = ZarrExplorerWidget(viewer)
    viewer.window.add_dock_widget(widget, name="Zarr Explorer")
    napari.run()
