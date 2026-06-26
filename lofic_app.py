"""
================================================================================
LOFIC v6.0 - ULTIMATE FINAL EDITION
High-K MIM Capacitor Multi-Layer ML Optimizer
Physics-Guided ML + Complete UI + Excel Training

Author: V. Someswar Rao (NTHU - TSMC Joint Project)
Version: 6.0 FINAL
Color Scheme: ALL TEXT WHITE (Professional Dark Theme)
ML Integration: Physics-based v5.0 + User Excel Training v4.0
================================================================================
"""

import sys
import os
import zipfile
from datetime import datetime
import numpy as np
import pandas as pd
from PyQt5.QtWidgets import *
from PyQt5.QtCore import Qt, pyqtSignal, QThread
from PyQt5.QtGui import QFont, QColor
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error, f1_score
from sklearn.preprocessing import StandardScaler
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
import joblib


# ============================================================================
# PHYSICS SIMULATOR - v5.0 ML TRAINING ENGINE
# ============================================================================

class LOFICPhysicsSimulator:
    """
    Physics-based ML training engine for LOFIC thickness optimization (v6.0 clean).
    """

    # === Class-level physical constants ===
    EPSILON0 = 8.854e-12
    KB = 8.617e-5
    Q = 1.602e-19
    NU0 = 1e13
    TARGET_CAP = 15.0
    TARGET_LAG = 0.5


    @staticmethod
    def simulate_stack(t_buffer_nm, t_highk_nm, Dit_cm2eV,
                       Ea_eV, strain_percent, tet_enabled, fps):
        """
        Physics simulation used for ML dataset generation.
        """

        # Geometry
        area_m2 = (2e-6) * (2e-6)
        k_buffer = 9.0
        k_highk = 22.5
        d_buffer = t_buffer_nm * 1e-9
        d_highk = t_highk_nm * 1e-9

        # Capacitance calculation
        C1 = LOFICPhysicsSimulator.EPSILON0 * k_buffer * area_m2 / d_buffer
        C2 = LOFICPhysicsSimulator.EPSILON0 * k_highk * area_m2 / d_highk
        C_series = 1.0 / (1.0 / C1 + 1.0 / C2)

        cap_density = (C_series * 1e15) / 4.0

        # === Trap physics ===
        Ea_intrinsic = 0.5
        delta_Ea_strain = 0.0007 * strain_percent
        delta_Ea_TET = 0.0005 if tet_enabled else 0.0
        Ea_eff = Ea_intrinsic - delta_Ea_TET - delta_Ea_strain

        emission_rate = LOFICPhysicsSimulator.NU0 * np.exp(
            -Ea_eff / (LOFICPhysicsSimulator.KB * 300)
        )
        tau = 1.0 / emission_rate

        # Frame emission
        t_frame = 1.0 / float(fps)
        F_emit = 1.0 - np.exp(-t_frame / tau)

        # Trap calculation
        area_cm2 = 4e-8
        interface_trapped = Dit_cm2eV * area_cm2 * 1.0
        Q_stored = C_series * 1.0
        electrons = Q_stored / LOFICPhysicsSimulator.Q

        trapped_frac = interface_trapped / (electrons + 1e-30)
        lag_percent = trapped_frac * (1.0 - F_emit) * 100.0

        return cap_density, lag_percent


    @staticmethod
    def generate_dataset(n_samples=3000):
        """
        Generate physics-consistent dataset for ML training.
        """

        rows = []

        for _ in range(n_samples):

            t_buf = np.random.uniform(1.0, 3.0)
            t_hk = np.random.uniform(4.0, 10.0)
            Dit = 10.0 ** np.random.uniform(10.0, 12.0)
            strain = np.random.choice([0.0, 0.2, 0.5])
            TET = np.random.choice([0, 1])
            fps = int(np.random.choice([30, 60, 120]))

            cap, lag = LOFICPhysicsSimulator.simulate_stack(
                t_buf, t_hk, Dit, 0.5, strain, TET, fps
            )

            good = int(
                (cap >= LOFICPhysicsSimulator.TARGET_CAP)
                and (lag <= LOFICPhysicsSimulator.TARGET_LAG)
            )

            rows.append([
                t_buf,
                t_hk,
                Dit,
                strain,
                TET,
                fps,
                cap,
                lag,
                good
            ])

        cols = [
            't_buffer_nm',
            't_highk_nm',
            'Dit_cm2eV',
            'strain_percent',
            'tet_enabled',
            'fps',
            'cap_density',
            'lag_percent',
            'GOOD'
        ]

        return pd.DataFrame(rows, columns=cols)


# ============================================================================
# THREADING - ML TRAINING IN BACKGROUND
# ============================================================================

class MLTrainerThread(QThread):
    """Background ML trainer to prevent UI freeze."""
    
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    
    def __init__(self, n_samples=3000):
        super().__init__()
        self.n_samples = n_samples
    
    def run(self):
        try:
            df = LOFICPhysicsSimulator.generate_dataset(self.n_samples)
            
            X = df[['t_buffer_nm', 't_highk_nm', 'Dit_cm2eV', 'strain_percent', 'tet_enabled', 'fps']].values
            y_reg = df[['cap_density', 'lag_percent']].values
            y_cls = df['GOOD'].values
            
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            X_train, X_test, y_reg_train, y_reg_test = train_test_split(X_scaled, y_reg, test_size=0.2, random_state=42)
            _, _, y_cls_train, y_cls_test = train_test_split(X_scaled, y_cls, test_size=0.2, random_state=42)
            
            reg = RandomForestRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1)
            clf = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
            
            reg.fit(X_train, y_reg_train)
            clf.fit(X_train, y_cls_train)
            
            reg_mae = mean_absolute_error(y_reg_test, reg.predict(X_test))
            cls_acc = accuracy_score(y_cls_test, clf.predict(X_test))
            
            joblib.dump(reg, 'lofic_v6_reg.pkl')
            joblib.dump(clf, 'lofic_v6_cls.pkl')
            joblib.dump(scaler, 'lofic_v6_scaler.pkl')
            
            self.finished.emit({'status': 'success', 'reg_mae': reg_mae, 'cls_acc': cls_acc, 'n_samples': len(X)})
        
        except Exception as e:
            self.error.emit(str(e))


class UserExcelTrainerThread(QThread):
    """Background trainer for user-supplied Excel data."""
    
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    
    def __init__(self, df):
        super().__init__()
        self.df = df
    
    def run(self):
        try:
            feature_cols = [col for col in self.df.columns if col.lower() != 'defect_label']
            
            if 'defect_label' not in self.df.columns:
                self.error.emit("Missing 'defect_label' column in Excel file")
                return
            
            X = self.df[feature_cols].dropna().values
            y = self.df['defect_label'].dropna().values
            
            if len(X) < 5:
                self.error.emit("Need at least 5 samples for training")
                return
            
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
            
            clf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
            clf.fit(X_train, y_train)
            
            y_pred = clf.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            joblib.dump(clf, 'lofic_v6_user_model.pkl')
            joblib.dump(scaler, 'lofic_v6_user_scaler.pkl')
            joblib.dump(feature_cols, 'lofic_v6_features.pkl')
            
            self.finished.emit({'status': 'success', 'accuracy': accuracy, 'f1': f1, 'n_samples': len(X), 'features': len(feature_cols)})
        
        except Exception as e:
            self.error.emit(str(e))


# ============================================================================
# MAIN GUI - LOFIC v6.0 ULTIMATE
# ============================================================================

class LOFICUltimateAnalyzer(QMainWindow):
    """
    LOFIC v6.0 - Ultimate Multi-Layer ML Analyzer
    Physics-based ML + User Excel Training + Complete Multi-Layer Support
    ALL TEXT IN WHITE
    """
    
    MATERIALS = {
        'HfO2': {'k': 22.5, 'Eg': 5.8, 'name': 'Hafnium Oxide'},
        'ZrO2': {'k': 25, 'Eg': 5.8, 'name': 'Zirconia'},
        'Al2O3': {'k': 9, 'Eg': 8.8, 'name': 'Alumina'},
        'SiO2': {'k': 3.9, 'Eg': 9.0, 'name': 'Silicon Dioxide'},
        'HfZrO': {'k': 27.5, 'Eg': 5.5, 'name': 'HfZrO (Ferroelectric)'},
        'La2O3': {'k': 29, 'Eg': 5.3, 'name': 'Lanthanum Oxide'},
        'TiO2': {'k': 80, 'Eg': 3.0, 'name': 'Titanium Dioxide'},
        'Y2O3': {'k': 15, 'Eg': 6.0, 'name': 'Yttrium Oxide'}
    }
    def toggle_tet(self):
        """Enable/disable TET fields"""
        enabled = self.tet_enable.isChecked()
        self.tet_voltage.setEnabled(enabled)
        self.tet_pulse_width.setEnabled(enabled)
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Rao's v1.0 Ultimate - Multi-Layer Analyzer")
        self.setGeometry(50, 50, 1950, 1100)
        self.setStyleSheet("background-color:  #e5e7eb;")
        
        # Physical constants
        self.epsilon0 = 8.854e-12
        self.k_B = 8.617e-5
        self.q = 1.602e-19
        self.nu0 = 1e8
        
        # Results storage
        self.total_capacitance = 0.0
        self.stored_electrons = 0.0
        self.image_lag = 0.0
        self.trap_emission_time = 0.0
        self.defect_density = 0.0
        
        # Multi-layer config
        self.num_layers = 2
        self.max_layers = 12
        self.layer_configs = {}
        
        # ML components
        self.ml_model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = []
        self.training_data_df = None
        
        # v5.0 Physics ML
        self.ml_reg = None
        self.ml_clf = None
        self.ml_scaler = None
        self.ml_v5_trained = False
        
        self.trainer_thread = None
        self.recommendation_data = []
        
        self.init_ui()
    
    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(15, 15, 15, 15)
        
        left_panel = self.create_left_panel()
        main_layout.addWidget(left_panel, 2)
        
        right_panel = self.create_right_panel()
        main_layout.addWidget(right_panel, 3)
        
        self.statusBar().showMessage("Ready - = Ultimate Multi-Layer ML Analyzer")
        self.statusBar().setStyleSheet("color: #FFFFFF; font-size: 13px; font-weight: bold; background-color: #2a2a2a;")
    
    def get_white_label_style(self):
        """All labels WHITE"""
        return "color: #111827; font-size: 14px; font-weight: bold;"
    
    def get_white_small_label(self):
        return "color: #374151; font-size: 11px;"
    
    def get_white_hint_label(self):
        return "color: #6b7280; font-size: 10px; font-style: italic;"
    
    def get_input_style(self):
        return """
        QLineEdit {
            background-color: #ffffff;
            color: #111827;
            border: 2px solid #d8b4fe;
            border-radius: 6px;
            padding: 8px;
            font-size: 13px;
            font-weight: bold;
        }
        QLineEdit:focus {
            border: 2px solid #2563eb;
            background-color: #eff6ff;
        }
        """

    
    def get_combo_style(self):
        return """
        QComboBox {
            background-color: #ffffff;
            color: #2e1065;
            border: 2px solid #d8b4fe;
            border-radius: 6px;
            padding: 8px;
            font-size: 12px;
            font-weight: bold;
        }
        QComboBox QAbstractItemView {
            background-color: #faf5ff;
            color: #2e1065;
            selection-background-color: #c084fc;
        }
        """

    
    def get_button_style(self, bg_color, hover_color):
        return f"""
        QPushButton {{
            background-color: {bg_color};
            color: #FFFFFF;
            border: none;
            border-radius: 8px;
            padding: 10px;
            font-size: 12px;
            font-weight: bold;
        }}
        QPushButton:hover {{
            background-color: {hover_color};
        }}
        QPushButton:pressed {{
            background-color: #000000;
        }}
        """
    
    def get_tab_style(self):
        return """
        QTabWidget {
            background-color: #f5f5f7;
        }
        QTabBar::tab {
            background-color: #e5e7eb;
            color: #111827;
            padding: 8px 18px;
            border-radius: 6px;
            font-weight: 600;
        }
        QTabBar::tab:selected {
            background-color: #0f766e;
            color: #ffffff;
        }
        QTabBar::tab:hover {
            background-color: #bfdbfe;
        }
        """

    
    def get_checkbox_style(self):
        return """
        QCheckBox {
            color: #FFFFFF;
            font-size: 12px;
            font-weight: bold;
            spacing: 10px;
        }
        QCheckBox::indicator {
            width: 20px;
            height: 20px;
            background-color: #2a2a2a;
            border: 2px solid #3a3a3a;
            border-radius: 4px;
        }
        QCheckBox::indicator:checked {
            background-color: #00acc1;
            border: 2px solid #00acc1;
        }
        """
    
    def get_spinbox_style(self):
        return """
        QSpinBox {
            background-color: #2a2a2a;
            color: #FFFFFF;
            border: 2px solid #3a3a3a;
            border-radius: 5px;
            padding: 8px;
            font-size: 13px;
            font-weight: bold;
        }
        QSpinBox::up-button, QSpinBox::down-button {
            background-color: #3a3a3a;
            color: #FFFFFF;
            border: none;
        }
        """
    
    def get_table_style(self):
        return """
        QTableWidget {
            background-color: #1a1a1a;
            color: #FFFFFF;
            gridline-color: #3a3a3a;
            border: 1px solid #3a3a3a;
        }
        QTableWidget::item {
            padding: 5px;
            color: #FFFFFF;
        }
        QTableWidget::item:selected {
            background-color: #00acc1;
        }
        QHeaderView::section {
            background-color: #2a2a2a;
            color: #FFFFFF;
            padding: 5px;
            border: 1px solid #3a3a3a;
        }
        """
    
    def create_input(self, default_value, label_text):
        container = QWidget(self)

        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)

        label = QLabel(label_text)
        label.setStyleSheet(self.get_white_small_label())
        layout.addWidget(label)

        input_field = QLineEdit(default_value)
        input_field.setStyleSheet(self.get_input_style())
        input_field.setMinimumHeight(40)
        layout.addWidget(input_field)

        # VERY IMPORTANT LINE
        container.input = input_field

        return container

    
    def create_left_panel(self):
        """Left panel with all input tabs"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(12)
        layout.setContentsMargins(12, 12, 12, 12)
        
        # Header
        header = QLabel("Rao's Ultimate Optimizer")
        header.setFont(QFont("Segoe UI", 16, QFont.Bold))
        header.setStyleSheet("color: #FFFFFF; padding: 10px; background-color: #2a2a2a; border-radius: 8px;")
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)
        
        # Tabs
        input_tabs = QTabWidget()
        input_tabs.setStyleSheet(self.get_tab_style())
        
        stack_tab = self.create_stack_tab()
        device_tab = self.create_device_tab()
        trap_tab = self.create_trap_tab()
        strain_tab = self.create_strain_tab()
        ml_tab = self.create_ml_training_tab()
        ml_opt_tab = self.create_ml_optimize_tab()
        project_tab = self.create_project_tab()
        guide_tab = self.create_guide_tab()
        
        input_tabs.addTab(stack_tab, "Stack Layers")
        input_tabs.addTab(device_tab, "Device Params")
        input_tabs.addTab(trap_tab, "Trap Dynamics")
        input_tabs.addTab(strain_tab, "Strain & TET")
        input_tabs.addTab(ml_tab, "ML Training")
        input_tabs.addTab(ml_opt_tab, "ML Optimize")
        input_tabs.addTab(project_tab, "Save/Load")
        input_tabs.addTab(guide_tab, "Guide")
        
        layout.addWidget(input_tabs)
        
        # Calculate button
        calc_btn = QPushButton("CALCULATE PERFORMANCE")
        calc_btn.setStyleSheet(self.get_button_style("#00796b", "#004d40"))
        calc_btn.setMinimumHeight(60)
        calc_btn.setFont(QFont("Segoe UI", 13, QFont.Bold))
        calc_btn.clicked.connect(self.calculate_all)
        layout.addWidget(calc_btn)
        
        return panel
    
    # ========== STACK TAB ==========
    def create_stack_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(15)
        layout.setContentsMargins(12, 15, 12, 15)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea {border: none; background: transparent;}")
        
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)
        scroll_layout.setSpacing(15)
        
        # Layer count
        layer_count_label = QLabel("Number of Additional Layers (2-12 total):")
        layer_count_label.setStyleSheet(self.get_white_label_style())
        scroll_layout.addWidget(layer_count_label)
        
        self.layer_count_spinbox = QSpinBox()
        self.layer_count_spinbox.setMinimum(0)
        self.layer_count_spinbox.setMaximum(10)
        self.layer_count_spinbox.setValue(1)
        self.layer_count_spinbox.setStyleSheet(self.get_spinbox_style())
        self.layer_count_spinbox.setMinimumHeight(45)
        self.layer_count_spinbox.valueChanged.connect(self.update_layer_count)
        scroll_layout.addWidget(self.layer_count_spinbox)
        
        scroll_layout.addSpacing(20)
        
        # Layer 1
        layer1_label = QLabel("LAYER 1 (BUFFER/INTERFACE):")
        layer1_label.setStyleSheet("color: #4fc3f7; font-size: 13px; font-weight: bold; border-bottom: 2px solid #4fc3f7;")
        scroll_layout.addWidget(layer1_label)
        
        self.layer1_material = QComboBox()
        self.layer1_material.addItems(['SiO2', 'Al2O3', 'HfO2', 'ZrO2', 'HfZrO', 'La2O3', 'TiO2', 'Y2O3'])
        self.layer1_material.setStyleSheet(self.get_combo_style())
        self.layer1_material.setMinimumHeight(45)
        scroll_layout.addWidget(self.layer1_material)
        
        self.layer1_thickness = self.create_input("2.0", "Thickness (nm)")
        scroll_layout.addWidget(self.layer1_thickness)
        
        scroll_layout.addSpacing(15)
        
        # Layer 2
        layer2_label = QLabel("LAYER 2 (HIGH-K DIELECTRIC):")
        layer2_label.setStyleSheet("color: #4fc3f7; font-size: 13px; font-weight: bold; border-bottom: 2px solid #4fc3f7;")
        scroll_layout.addWidget(layer2_label)
        
        self.layer2_material = QComboBox()
        self.layer2_material.addItems(['HfO2', 'ZrO2', 'HfZrO', 'La2O3', 'Al2O3', 'SiO2', 'TiO2', 'Y2O3'])
        self.layer2_material.setStyleSheet(self.get_combo_style())
        self.layer2_material.setMinimumHeight(45)
        scroll_layout.addWidget(self.layer2_material)
        
        self.layer2_thickness = self.create_input("8.0", "Thickness (nm)")
        scroll_layout.addWidget(self.layer2_thickness)
        
        scroll_layout.addSpacing(20)
        
        # Dynamic layers 3-12
        self.dynamic_layer_widgets = {}
        for i in range(3, self.max_layers + 1):
            self.dynamic_layer_widgets[i] = {
                'label': QLabel(f"LAYER {i}:"),
                'material': QComboBox(),
                'thickness': self.create_input("3.0", "Thickness (nm)"),
                'container': QWidget()
            }
            
            self.dynamic_layer_widgets[i]['material'].addItems(list(self.MATERIALS.keys()))
            self.dynamic_layer_widgets[i]['material'].setStyleSheet(self.get_combo_style())
            self.dynamic_layer_widgets[i]['material'].setMinimumHeight(45)
            self.dynamic_layer_widgets[i]['label'].setStyleSheet(self.get_white_small_label())
            
            container_layout = QVBoxLayout(self.dynamic_layer_widgets[i]['container'])
            container_layout.setSpacing(10)
            container_layout.addWidget(self.dynamic_layer_widgets[i]['label'])
            container_layout.addWidget(self.dynamic_layer_widgets[i]['material'])
            container_layout.addWidget(self.dynamic_layer_widgets[i]['thickness'])
            
            scroll_layout.addWidget(self.dynamic_layer_widgets[i]['container'])
            self.dynamic_layer_widgets[i]['container'].setVisible(False)
        
        scroll_layout.addStretch()
        scroll.setWidget(scroll_widget)
        layout.addWidget(scroll)
        
        return tab
    
    def update_layer_count(self):
        """Update visible layers"""
        count = self.layer_count_spinbox.value()
        self.num_layers = 2 + count
        
        for i in range(3, self.max_layers + 1):
            visible = i < self.num_layers + 3
            self.dynamic_layer_widgets[i]['container'].setVisible(visible)
    
    # ========== DEVICE TAB ==========
    def create_device_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(18)
        layout.setContentsMargins(12, 15, 12, 15)
        
        area_label = QLabel("Pixel Area (micrometers):")
        area_label.setStyleSheet(self.get_white_label_style())
        layout.addWidget(area_label)
        
        area_layout = QHBoxLayout()
        self.pixel_width = self.create_input("2.0", "Width")
        self.pixel_height = self.create_input("2.0", "Height")
        area_layout.addWidget(self.pixel_width)
        sep_label = QLabel("×")
        sep_label.setStyleSheet("color: #FFFFFF; font-size: 18px; font-weight: bold;")
        area_layout.addWidget(sep_label)
        area_layout.addWidget(self.pixel_height)
        layout.addLayout(area_layout)
        
        layout.addSpacing(15)
        
        volt_label = QLabel("Operating Voltage (V):")
        volt_label.setStyleSheet(self.get_white_label_style())
        layout.addWidget(volt_label)
        self.operating_voltage = self.create_input("1.0", "Voltage")
        layout.addWidget(self.operating_voltage)
        
        layout.addSpacing(15)
        
        temp_label = QLabel("Operating Temperature (K):")
        temp_label.setStyleSheet(self.get_white_label_style())
        layout.addWidget(temp_label)
        self.temperature = self.create_input("300", "Temperature")
        layout.addWidget(self.temperature)
        
        layout.addSpacing(15)
        
        fps_label = QLabel("Camera Frame Rate (fps):")
        fps_label.setStyleSheet(self.get_white_label_style())
        layout.addWidget(fps_label)
        
        self.frame_rate = QComboBox()
        self.frame_rate.addItems(['30 fps', '60 fps', '120 fps', '240 fps'])
        self.frame_rate.setStyleSheet(self.get_combo_style())
        self.frame_rate.setMinimumHeight(45)
        layout.addWidget(self.frame_rate)
        
        layout.addStretch()
        
        return tab
        ea_note = QLabel("Intrinsic Trap Energy Ea = 0.5 eV (Fixed)")
        ea_note.setStyleSheet(self.get_white_hint_label())
        layout.addWidget(ea_note)

    
    # ========== TRAP TAB ==========
    def create_trap_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(18)
        layout.setContentsMargins(12, 15, 12, 15)
        
        dit_label = QLabel("Interface Trap Density Dit (cm-2eV-1):")
        dit_label.setStyleSheet(self.get_white_label_style())
        layout.addWidget(dit_label)
        
        dit_hint = QLabel("Typical: 1e10 - 1e12 cm-2eV-1")
        dit_hint.setStyleSheet(self.get_white_hint_label())
        layout.addWidget(dit_hint)
        
        self.trap_density = self.create_input("1e11", "Scientific notation")
        layout.addWidget(self.trap_density)
        
        layout.addSpacing(15)
        
        bulk_label = QLabel("Bulk Trap Density (cm-3):")
        bulk_label.setStyleSheet(self.get_white_label_style())
        layout.addWidget(bulk_label)
        
        bulk_hint = QLabel("Typical: 1e17 - 1e19 cm-3")
        bulk_hint.setStyleSheet(self.get_white_hint_label())
        layout.addWidget(bulk_hint)
        
        self.bulk_trap_density = self.create_input("1e18", "Scientific notation")
        layout.addWidget(self.bulk_trap_density)
        
        layout.addSpacing(15)
        
        ea_label = QLabel("Trap Activation Energy Ea (eV):")
        ea_label.setStyleSheet(self.get_white_label_style())
        layout.addWidget(ea_label)
        
        ea_hint = QLabel("Shallow: 0.2-0.4 | Medium: 0.5 | Deep: 0.7-1.0")
        ea_hint.setStyleSheet(self.get_white_hint_label())
        layout.addWidget(ea_hint)
        
                
        layout.addStretch()
        
        return tab
    
    
    # ========== STRAIN TAB ==========
    def create_strain_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(18)
        layout.setContentsMargins(12, 15, 12, 15)
        
        strain_label = QLabel("Applied Tensile Strain (%):")
        strain_label.setStyleSheet(self.get_white_label_style())
        layout.addWidget(strain_label)
        
        strain_hint = QLabel("Effect: 70 meV reduction per 1% strain")
        strain_hint.setStyleSheet(self.get_white_hint_label())
        layout.addWidget(strain_hint)
        
        self.strain_level = QComboBox()
        self.strain_level.addItems(['0.0% (No strain)', '0.2%', '0.5%', '1.0%', '1.5%', '2.0%'])
        self.strain_level.setStyleSheet(self.get_combo_style())
        self.strain_level.setMinimumHeight(45)
        layout.addWidget(self.strain_level)
        
        layout.addSpacing(15)
        
        tet_label = QLabel("TET (Trap-Release Terminal):")
        tet_label.setStyleSheet(self.get_white_label_style())
        layout.addWidget(tet_label)
        
        tet_hint = QLabel("Effect: 10x speedup from field-assisted detrapping")
        tet_hint.setStyleSheet(self.get_white_hint_label())
        layout.addWidget(tet_hint)
        
        self.tet_enable = QCheckBox("Enable TET Field-Assisted Detrapping")
        self.tet_enable.setChecked(False)
        self.tet_enable.setStyleSheet(self.get_checkbox_style())
        self.tet_enable.stateChanged.connect(self.toggle_tet)
        layout.addWidget(self.tet_enable)
        
        self.tet_voltage = self.create_input("3.0", "TET Pulse Voltage (V)")
        self.tet_voltage.setEnabled(False)
        layout.addWidget(self.tet_voltage)
        
        self.tet_pulse_width = self.create_input("100", "TET Pulse Width (ns)")
        self.tet_pulse_width.setEnabled(False)
        layout.addWidget(self.tet_pulse_width)
        
        layout.addStretch()
        
        return tab
    def _draw_box(self, ax, x, y, z, dx, dy, dz,
                color="#cccccc", alpha=0.5, edgecolor="#000000"):
        from itertools import product

        X = [x, x + dx]
        Y = [y, y + dy]
        Z = [z, z + dz]
        verts = list(product(X, Y, Z))

        faces = [
            [verts[i] for i in [0, 1, 3, 2]],
            [verts[i] for i in [4, 5, 7, 6]],
            [verts[i] for i in [0, 1, 5, 4]],
            [verts[i] for i in [2, 3, 7, 6]],
            [verts[i] for i in [0, 2, 6, 4]],
            [verts[i] for i in [1, 3, 7, 5]],
        ]

        box = Poly3DCollection(
            faces,
            facecolors=color,
            edgecolors=edgecolor,
            alpha=alpha,
            linewidths=0.5,
        )
        ax.add_collection3d(box)
        
        def toggle_tet(self):
            """Enable/disable TET fields"""
            enabled = self.tet_enable.isChecked()
            self.tet_voltage.setEnabled(enabled)
            self.tet_pulse_width.setEnabled(enabled)
    def update_3d_mim_view(self):
        ax = self.mim3d_ax
        ax.clear()

        # Overall device box (µm) – from thesis
        Lx, Ly, Lz = 0.84, 1.20, 0.42
        trench_width = 0.15
        trench_depth = 0.25

        # Centered trench
        x0 = (Lx - trench_width) / 2.0
        y0 = 0.0

        # Substrate (light grey, semi-transparent)
        self._draw_box(ax, 0.0, 0.0, 0.0,
                    Lx, Ly, Lz,
                    color="#e5e7eb", alpha=0.35, edgecolor="#9ca3af")

        # Trench cavity (white inside)
        self._draw_box(ax, x0, y0, 0.0,
                    trench_width, Ly, trench_depth,
                    color="#ffffff", alpha=1.0, edgecolor="#6b7280")

        # Utility: nm → µm
        nm_to_um = lambda t_nm: t_nm * 1e-3

        # Example 3D stack along trench sidewall: TiO2/Al2O3/ZrO2
        t_tio2_um = nm_to_um(3.0)
        t_al2o3_um = nm_to_um(2.0)
        t_zro2_um = nm_to_um(2.0)

        z_start = trench_depth
        stack_dx = trench_width * 0.25  # thicker visually

        # TiO2 (gold)
        self._draw_box(
            ax,
            x0 - stack_dx, y0, z_start,
            stack_dx, Ly, t_tio2_um,
            color="#fbbf24", alpha=0.95
        )
        # Al2O3 (blue)
        self._draw_box(
            ax,
            x0 - 2 * stack_dx, y0, z_start,
            stack_dx, Ly, t_al2o3_um,
            color="#3b82f6", alpha=0.95
        )
        # ZrO2 (green)
        self._draw_box(
            ax,
            x0 - 3 * stack_dx, y0, z_start,
            stack_dx, Ly, t_zro2_um,
            color="#22c55e", alpha=0.95
        )

        # Top TiN electrode (dark)
        self._draw_box(
            ax,
            0.0, 0.0, Lz - 0.03,
            Lx, Ly, 0.03,
            color="#111827", alpha=0.95
        )

        # View & styling
        ax.set_xlim(0, Lx)
        ax.set_ylim(0, Ly)
        ax.set_zlim(0, Lz)
        ax.view_init(elev=28, azim=-50)

        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        ax.set_zlabel("z (µm)")

        # Cleaner look: light grid, thin lines
        ax.xaxis._axinfo["grid"]['color'] = (0.85, 0.85, 0.85, 1)
        ax.yaxis._axinfo["grid"]['color'] = (0.85, 0.85, 0.85, 1)
        ax.zaxis._axinfo["grid"]['color'] = (0.85, 0.85, 0.85, 1)

        self.mim3d_canvas.draw()
    # ========== ML TRAINING TAB (v4.0 - User Excel) ==========
    def create_ml_training_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(15)
        layout.setContentsMargins(12, 15, 12, 15)
        
        title = QLabel("ML DEFECT DETECTION TRAINING (v4.0)")
        title.setStyleSheet("color: #FFFFFF; font-size: 14px; font-weight: bold; padding: 5px;")
        layout.addWidget(title)
        
        info = QLabel("Upload Excel with features + 'defect_label' column (0=Good, 1=Defect)")
        info.setStyleSheet("color: #FFFFFF; font-size: 11px; padding: 10px; background: #2a2a2a; border-radius: 5px;")
        info.setWordWrap(True)
        layout.addWidget(info)
        
        self.ml_train_btn = QPushButton("Upload Excel and Train Model")
        self.ml_train_btn.setStyleSheet(self.get_button_style("#4caf50", "#388e3c"))
        self.ml_train_btn.setMinimumHeight(50)
        self.ml_train_btn.setFont(QFont("Segoe UI", 11, QFont.Bold))
        self.ml_train_btn.clicked.connect(self.train_ml_model)
        layout.addWidget(self.ml_train_btn)
        
        self.ml_status_display = QTextEdit()
        self.ml_status_display.setReadOnly(True)
        self.ml_status_display.setStyleSheet("QTextEdit { background: #ffffff; color: #2e1065; border: 2px solid #d8b4fe; border-radius: 6px; padding: 12px; font-family: Courier New; font-size: 10px; }")
        self.ml_status_display.setMaximumHeight(180)
        self.ml_status_display.setText("Waiting for training data...")
        layout.addWidget(self.ml_status_display)
        
        load_btn = QPushButton("Load Existing Model")
        load_btn.setStyleSheet(self.get_button_style("#2196f3", "#1976d2"))
        load_btn.setMinimumHeight(45)
        load_btn.setFont(QFont("Segoe UI", 11, QFont.Bold))
        load_btn.clicked.connect(self.load_existing_model)
        layout.addWidget(load_btn)
        
        self.model_status_label = QLabel("No model loaded")
        self.model_status_label.setStyleSheet("color: #ff9800; font-size: 11px; font-weight: bold;")
        layout.addWidget(self.model_status_label)
        
        layout.addStretch()
        
        return tab
    
    def train_ml_model(self):
        """Train user ML model from Excel"""
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Excel File", "", "Excel Files (*.xlsx *.xls)")
        
        if not file_path:
            return
        
        try:
            df = pd.read_excel(file_path)
            
            if 'defect_label' not in df.columns:
                QMessageBox.warning(self, "Error", "Excel must have 'defect_label' column")
                return
            
            self.ml_status_display.setText("Loading data...\nTraining ML model (background thread)...\n")
            QApplication.processEvents()
            
            self.trainer_thread = UserExcelTrainerThread(df)
            self.trainer_thread.finished.connect(self.on_ml_training_finished)
            self.trainer_thread.error.connect(self.on_ml_training_error)
            self.trainer_thread.start()
        
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load Excel: {str(e)}")
    
    def on_ml_training_finished(self, results):
        """Handle ML training completion"""
        if results['status'] == 'success':
            msg = f"""ML Model Trained Successfully!

Accuracy: {results['accuracy']:.1%}
F1-Score: {results['f1']:.3f}
Samples: {results['n_samples']}
Features: {results['features']}

Model saved and ready to use."""
            
            self.ml_status_display.setText(msg)
            self.model_status_label.setText("✓ Model trained and loaded")
            self.model_status_label.setStyleSheet("color: #4caf50; font-size: 11px; font-weight: bold;")
            self.is_trained = True
    
    def on_ml_training_error(self, error_msg):
        """Handle ML training error"""
        self.ml_status_display.setText(f"Error: {error_msg}")
        self.model_status_label.setText("✗ Training failed")
        self.model_status_label.setStyleSheet("color: #f44336; font-size: 11px; font-weight: bold;")
    
    def load_existing_model(self):
        """Load previously trained model"""
        try:
            if os.path.exists('lofic_v6_user_model.pkl'):
                self.ml_model = joblib.load('lofic_v6_user_model.pkl')
                self.scaler = joblib.load('lofic_v6_user_scaler.pkl')
                self.feature_names = joblib.load('lofic_v6_features.pkl')
                self.is_trained = True
                
                self.model_status_label.setText("✓ Existing model loaded")
                self.model_status_label.setStyleSheet("color: #4caf50; font-size: 11px; font-weight: bold;")
                self.ml_status_display.setText("Existing ML model loaded successfully!\nReady for predictions.")
            else:
                QMessageBox.info(self, "Info", "No existing model found")
        
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load model: {str(e)}")
    
    # ========== ML OPTIMIZE TAB (v5.0 - Physics-based) ==========
    def create_ml_optimize_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(15)
        layout.setContentsMargins(12, 15, 12, 15)
        
        title = QLabel("ML THICKNESS OPTIMIZER (v5.0 Physics-Based)")
        title.setStyleSheet("color: #FFFFFF; font-size: 13px; font-weight: bold; padding: 5px;")
        layout.addWidget(title)
        
        info = QLabel("Auto-generates physics training data.\nRecommends optimal buffer/high-K thicknesses.\nTarget: Cap ≥ 15 fF/µm², Lag ≤ 0.5%")
        info.setStyleSheet("color: #FFFFFF; font-size: 11px; padding: 10px; background: #2a2a2a; border-radius: 5px;")
        info.setWordWrap(True)
        layout.addWidget(info)
        
        btn_layout = QHBoxLayout()
        
        self.ml_train_v5_btn = QPushButton("Train Physics ML (3000)")
        self.ml_train_v5_btn.setStyleSheet(self.get_button_style("#4caf50", "#388e3c"))
        self.ml_train_v5_btn.setMinimumHeight(50)
        self.ml_train_v5_btn.setFont(QFont("Segoe UI", 10, QFont.Bold))
        self.ml_train_v5_btn.clicked.connect(self.train_physics_ml)
        btn_layout.addWidget(self.ml_train_v5_btn)
        
        self.ml_opt_btn = QPushButton("Generate Recommendations")
        self.ml_opt_btn.setStyleSheet(self.get_button_style("#00acc1", "#00838f"))
        self.ml_opt_btn.setMinimumHeight(50)
        self.ml_opt_btn.setFont(QFont("Segoe UI", 10, QFont.Bold))
        self.ml_opt_btn.clicked.connect(self.run_ml_optimizer)
        btn_layout.addWidget(self.ml_opt_btn)
        
        layout.addLayout(btn_layout)
        
        self.ml_rec_table = QTableWidget()
        self.ml_rec_table.setColumnCount(5)
        self.ml_rec_table.setHorizontalHeaderLabels(['Buffer (nm)', 'High-K (nm)', 'Cap (fF/µm²)', 'Lag (%)', 'Status'])
        self.ml_rec_table.setStyleSheet(self.get_table_style())
        self.ml_rec_table.horizontalHeader().setStyleSheet("color: #FFFFFF; background-color: #2a2a2a;")
        self.ml_rec_table.setMaximumHeight(250)
        layout.addWidget(self.ml_rec_table)
        
        self.ml_opt_status = QLabel("Ready - Train Physics ML first")
        self.ml_opt_status.setStyleSheet("color: #4fc3f7; font-size: 11px; font-weight: bold;")
        layout.addWidget(self.ml_opt_status)
        
        layout.addStretch()
        
        return tab
    
    def train_physics_ml(self):
        """Train v5.0 physics-based ML"""
        self.ml_opt_status.setText("Generating physics dataset (3000 samples)...")
        QApplication.processEvents()
        
        self.trainer_thread = MLTrainerThread(3000)
        self.trainer_thread.finished.connect(self.on_physics_ml_trained)
        self.trainer_thread.error.connect(lambda e: self.ml_opt_status.setText(f"Error: {e}"))
        self.trainer_thread.start()
    
    def on_physics_ml_trained(self, results):
        """Physics ML training complete"""
        if results['status'] == 'success':
            msg = f"✓ Physics ML Trained\nMAE: {results['reg_mae']:.4f} | Acc: {results['cls_acc']:.1%}\nSamples: {results['n_samples']}"
            self.ml_opt_status.setText(msg)
            self.ml_v5_trained = True
            
            # Load models
            self.ml_reg = joblib.load('lofic_v6_reg.pkl')
            self.ml_clf = joblib.load('lofic_v6_cls.pkl')
            self.ml_scaler = joblib.load('lofic_v6_scaler.pkl')
    
    def run_ml_optimizer(self):
        """Generate thickness recommendations"""
        if not self.ml_v5_trained:
            QMessageBox.warning(self, "Warning", "Train Physics ML first!")
            return
        
        self.ml_opt_status.setText("Generating recommendations...")
        QApplication.processEvents()
        
        self.recommendation_data = []
        
        for tb in np.linspace(1, 3, 20):
            for th in np.linspace(4, 9, 30):
                current_strain = float(self.strain_level.currentText().split('%')[0])
                current_tet = 1 if self.tet_enable.isChecked() else 0
                current_fps = int(self.frame_rate.currentText().split()[0])

                X = np.array([[tb, th, 1e11, current_strain, current_tet, current_fps]])

                Xs = self.ml_scaler.transform(X)
                
                cap, lag = self.ml_reg.predict(Xs)[0]
                good = self.ml_clf.predict(Xs)[0]
                
                if good and cap >= 15.0 and lag <= 0.5:
                    self.recommendation_data.append((tb, th, cap, lag))
        
        # Sort by capacitance (descending), then lag (ascending)
        self.recommendation_data.sort(key=lambda x: (-x[2], x[3]))
        
        # Display top 10
        self.ml_rec_table.setRowCount(0)
        for i, (tb, th, cap, lag) in enumerate(self.recommendation_data[:10]):
            self.ml_rec_table.insertRow(i)
            
            self.ml_rec_table.setItem(i, 0, QTableWidgetItem(f"{tb:.2f}"))
            self.ml_rec_table.setItem(i, 1, QTableWidgetItem(f"{th:.2f}"))
            self.ml_rec_table.setItem(i, 2, QTableWidgetItem(f"{cap:.2f}"))
            self.ml_rec_table.setItem(i, 3, QTableWidgetItem(f"{lag:.3f}"))
            
            status = "OPTIMAL" if i == 0 else "GOOD"
            self.ml_rec_table.setItem(i, 4, QTableWidgetItem(status))
            
            for col in range(5):
                item = self.ml_rec_table.item(i, col)
                item.setForeground(QColor("#FFFFFF"))
        
        self.ml_opt_status.setText(f"✓ Generated {len(self.recommendation_data)} recommendations (showing top 10)")
    
    # ========== PROJECT TAB ==========
    def create_project_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(15)
        layout.setContentsMargins(12, 15, 12, 15)
        
        title = QLabel("PROJECT MANAGER")
        title.setStyleSheet("color: #FFFFFF; font-size: 13px; font-weight: bold;")
        layout.addWidget(title)
        
        info = QLabel("Save/load projects with all settings and ML models")
        info.setStyleSheet("color: #FFFFFF; font-size: 11px; padding: 10px; background: #2a2a2a; border-radius: 5px;")
        info.setWordWrap(True)
        layout.addWidget(info)
        
        save_btn = QPushButton("SAVE PROJECT ZIP")
        save_btn.setStyleSheet(self.get_button_style("#f59e0b", "#d97706"))
        save_btn.setMinimumHeight(48)
        save_btn.setFont(QFont("Segoe UI", 11, QFont.Bold))
        save_btn.clicked.connect(self.save_project_zip)
        layout.addWidget(save_btn)
        
        load_btn = QPushButton("LOAD PROJECT ZIP")
        load_btn.setStyleSheet(self.get_button_style("#0ea5e9", "#0284c7"))
        load_btn.setMinimumHeight(48)
        load_btn.setFont(QFont("Segoe UI", 11, QFont.Bold))
        load_btn.clicked.connect(self.load_project_zip)
        layout.addWidget(load_btn)
        
        self.project_log = QTextEdit()
        self.project_log.setMaximumHeight(140)
        self.project_log.setStyleSheet("QTextEdit { background: #1a1a1a; color: #10b981; border: 2px solid #2a2a2a; padding: 8px; font-size: 11px; border-radius: 5px; }")
        self.project_log.setText("Ready - Save/load projects")
        layout.addWidget(self.project_log)
        
        layout.addStretch()
        
        return tab
    
    def save_project_zip(self):
        """Save project as ZIP"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            zip_path = f"LOFIC_Project_{timestamp}.zip"
            
            with zipfile.ZipFile(zip_path, 'w') as zf:
                # Save this script
                zf.write(__file__, "LOFIC_v6.py")
                
                # Save ML models if they exist
                for fname in ['lofic_v6_user_model.pkl', 'lofic_v6_user_scaler.pkl', 'lofic_v6_features.pkl',
                              'lofic_v6_reg.pkl', 'lofic_v6_cls.pkl', 'lofic_v6_scaler.pkl']:
                    if os.path.exists(fname):
                        zf.write(fname)
            
            self.project_log.setText(f"✓ Project saved: {zip_path}\n\nIncluded:\n- This script\n- ML models\n- All settings")
            self.statusBar().showMessage(f"Project saved: {zip_path}")
        
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Save failed: {str(e)}")
    
    def load_project_zip(self):
        """Load project from ZIP"""
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Project ZIP", "", "ZIP Files (*.zip)")
        
        if not file_path:
            return
        
        try:
            with zipfile.ZipFile(file_path, 'r') as zf:
                # Extract ML models
                for fname in zf.namelist():
                    if fname.endswith('.pkl'):
                        zf.extract(fname)
            
            # Load models
            if os.path.exists('lofic_v6_user_model.pkl'):
                self.ml_model = joblib.load('lofic_v6_user_model.pkl')
                self.is_trained = True
            
            self.project_log.setText(f"✓ Project loaded from {os.path.basename(file_path)}\n\nModels restored successfully")
            self.statusBar().showMessage(f"Project loaded: {file_path}")
        
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Load failed: {str(e)}")
    
    # ========== GUIDE TAB ==========
    def create_guide_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(15)
        layout.setContentsMargins(12, 15, 12, 15)
        
        title = QLabel("ANALYSIS GUIDE - Targets")
        title.setStyleSheet("color: #10b981; font-size: 13px; font-weight: bold;")
        layout.addWidget(title)
        
        guide_text = """
PERFORMANCE TARGETS:

Capacitance Density: 15-17 fF/µm²
(Higher values preferred)

ML Defect Prediction (v4.0):
- Good (Green): <20% probability
- Warning (Yellow): 20-50% probability  
- Defect (Red): >50% probability

Trap Emission Time:
- Target: <10 ms (30fps)
- Optimize: Use strain + TET

ML OPTIMIZER:
Physics-based recommendations for:
- Buffer thickness: 1-3 nm
- High-K thickness: 4-10 nm
- Targets: Cap ≥15 fF/µm², Lag ≤0.5%

RECOMMENDATIONS:

1. Enable TET Terminal
   - 10x speedup from field
   - Reduces lag significantly

2. Apply Tensile Strain
   - 0.5-1% recommended
   - 70 meV/% reduction in Ea

3. Optimize Layer Thickness
   - Buffer: 1-3 nm optimal
   - High-K: 6-8 nm optimal
   - Balances Cap and lag

4. Use ML Optimizer
   - Generate recommendations first
   - Validate with physics
   - Run DOE on promising stacks
"""
        
        guide = QLabel(guide_text)
        guide.setStyleSheet("color: #FFFFFF; font-size: 10px; padding: 12px; background: #1a1a1a; border-left: 4px solid #10b981; font-family: Courier New;")
        guide.setWordWrap(True)
        layout.addWidget(guide)
        
        layout.addStretch()
        
        return tab
    
    # ========== RIGHT PANEL - RESULTS ==========
    def create_right_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(12)
        
        results_tabs = QTabWidget()
        results_tabs.setStyleSheet(self.get_tab_style())
        
        cap_tab = self.create_capacitance_results_tab()
        defect_tab = self.create_defect_map_tab()
        band_tab = self.create_band_tab()
        emission_tab = self.create_emission_tab()
        viz_tab = self.create_visualization_tab()
        mim3d_tab = self.create_3d_mim_tab()

        
        results_tabs.addTab(cap_tab, "Capacitance")
        results_tabs.addTab(defect_tab, "Defect Map")
        results_tabs.addTab(band_tab, "Energy Bands")
        results_tabs.addTab(emission_tab, "Trap Dynamics")
        results_tabs.addTab(viz_tab, "Stack Visual")
        results_tabs.addTab(mim3d_tab, "3D MiM")

        
        layout.addWidget(results_tabs)
        
        status_group = QGroupBox("Performance Summary")
        status_group.setStyleSheet("QGroupBox { font-size: 13px; font-weight: bold; color: #FFFFFF; border: 2px solid #2a2a2a; border-radius: 8px; padding: 15px; background-color: #252525; } QGroupBox::title { subcontrol-origin: margin; left: 15px; padding: 0 8px; }")
        
        status_layout = QVBoxLayout(status_group)
        
        self.status_summary = QLabel("Click Calculate to see results")
        self.status_summary.setFont(QFont("Segoe UI", 11))
        self.status_summary.setStyleSheet("color: #000000; padding: 14px; line-height: 1.6;")
        self.status_summary.setAlignment(Qt.AlignTop)
        self.status_summary.setWordWrap(True)
        
        status_layout.addWidget(self.status_summary)
        
        layout.addWidget(status_group)
        
        return panel
    
    def create_capacitance_results_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea {border: none; background: #1a1a1a;}")
        
        self.cap_results_text = QTextEdit()
        self.cap_results_text.setReadOnly(True)
        self.cap_results_text.setStyleSheet("QTextEdit { background: #1a1a1a; color: #CCCCCC; border: 2px solid #2a2a2a; border-radius: 5px; padding: 12px; font-family: Courier New; font-size: 14px; }")
        
        scroll.setWidget(self.cap_results_text)
        layout.addWidget(scroll)
        
        return tab
    
    def create_defect_map_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.defect_canvas = self.create_canvas()
        layout.addWidget(self.defect_canvas)
        return tab
    
    def create_band_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.band_canvas = self.create_canvas()
        layout.addWidget(self.band_canvas)
        return tab
    
    def create_lag_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.lag_canvas = self.create_canvas()
        layout.addWidget(self.lag_canvas)
        return tab
    
    def create_emission_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.emission_canvas = self.create_canvas()
        layout.addWidget(self.emission_canvas)
        return tab
    
    def create_visualization_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        self.viz_canvas = self.create_canvas()
        layout.addWidget(self.viz_canvas)
        return tab
    
    def create_canvas(self):
        """Create matplotlib canvas"""
        canvas = FigureCanvas(Figure(figsize=(9, 6), facecolor='#ffffff'))
        canvas.figure.patch.set_facecolor('#ffffff')

        return canvas
    def create_3d_mim_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.mim3d_canvas = FigureCanvas(Figure(figsize=(8, 6), facecolor="#ffffff"))
        fig = self.mim3d_canvas.figure
        fig.patch.set_facecolor("#ffffff")
        self.mim3d_ax = fig.add_subplot(111, projection="3d")

        layout.addWidget(self.mim3d_canvas)
        toolbar = NavigationToolbar(self.mim3d_canvas, tab)
        layout.addWidget(toolbar)
        info = QLabel(
            "3D trench-type MiM geometry based on thesis structure:\n"
            "TiN electrodes with ZrO2 / Al2O3 / TiO2 stack in a trench."
        )
        info.setStyleSheet(self.get_white_hint_label())
        info.setWordWrap(True)
        layout.addWidget(info)
        self.update_3d_mim_view()
        return tab
    # ========== CALCULATIONS & PLOTTING ==========
    def calculate_all(self):
        """Main calculation routine"""
        self.statusBar().showMessage("Calculating performance...")
        QApplication.processEvents()
        
        try:
            # Get layer configuration
            layer1_mat = self.layer1_material.currentText()
            layer1_thick = float(self.layer1_thickness.input.text())
            layer2_mat = self.layer2_material.currentText()
            layer2_thick = float(self.layer2_thickness.input.text())
            
            layer_materials = [layer1_mat, layer2_mat]
            layer_thicknesses = [layer1_thick, layer2_thick]
            
            self.current_thicknesses = layer_thicknesses

            
            for i in range(3, self.num_layers + 1):
                mat = self.dynamic_layer_widgets[i]['material'].currentText()
                thick = float(self.dynamic_layer_widgets[i]['thickness'].input.text())
                layer_materials.append(mat)
                layer_thicknesses.append(thick)
            
            # Get device parameters
            width = float(self.pixel_width.input.text())
            height = float(self.pixel_height.input.text())
            voltage = float(self.operating_voltage.input.text())
            temp = float(self.temperature.input.text())
            Dit = float(self.trap_density.input.text())
            N_bulk = float(self.bulk_trap_density.input.text())

            
            Ea = 0.5  # Intrinsic trap energy fixed (Academic model)

            
            strain_text = self.strain_level.currentText()
            strain = float(strain_text.split('%')[0])
            
            fps_text = self.frame_rate.currentText()
            fps = int(fps_text.split()[0])
            frame_time = 1.0 / fps
            
            # Calculate capacitances
            area = (width * 1e-6) * (height * 1e-6)
            capacitances = []
            
            for mat, thick in zip(layer_materials, layer_thicknesses):
                k = self.MATERIALS[mat]['k']
                d = thick * 1e-9
                C = (self.epsilon0 * k * area) / d
                
                if self.MATERIALS[mat].get('ferroelectric', False):
                    ferroelectric_factor = 1 + 0.1 * abs(voltage)
                    C *= ferroelectric_factor
                
                capacitances.append(C)
            
            # Series capacitance
            inv_total = sum(1.0 / c for c in capacitances)
            self.total_capacitance = 1.0 / inv_total
            
            C_fF = self.total_capacitance * 1e15
            Q = self.total_capacitance * voltage
            self.stored_electrons = Q / self.q
            
            cap_density = C_fF / (width * height)
            
            # Trap emission
            Ea_intrinsic = 0.5  # fixed as per doc
            delta_Ea_strain = 0.07 * strain
            delta_Ea_TET = 0.0005 if self.tet_enable.isChecked() else 0.0

            Ea_effective = Ea_intrinsic - delta_Ea_TET - delta_Ea_strain
            
            self.current_Ea_eff = Ea_effective
            self.current_strain = strain
            self.current_tet = self.tet_enable.isChecked()

            # --- Effective Electric Field (UI approximation of COMSOL es.normE) ---
            # Total thickness in meters
            total_thickness_m = sum(layer_thicknesses) * 1e-9

            # Use operating voltage
            # Calculate displacement field D from series capacitor relation
            D = voltage / sum((thick*1e-9)/(self.MATERIALS[mat]['k'] * self.epsilon0)
                            for mat, thick in zip(layer_materials, layer_thicknesses))

            # Field inside high-k layer (choose layer 2 as example)
            k_highk = self.MATERIALS[layer_materials[1]]['k']
            E_effective = D / (self.epsilon0 * k_highk)


            # If TET enabled, add pulse voltage during detrapping
            if self.tet_enable.isChecked():
                tet_V = float(self.tet_voltage.input.text())
                E_effective += tet_V / total_thickness_m
            self.current_E_field = E_effective


            epsilon_r = 25
            beta = np.sqrt(self.q**3 / (np.pi * self.epsilon0 * epsilon_r))


            pf_factor = np.exp(beta * np.sqrt(E_effective) / (self.k_B * temp))
            emission_rate =  self.nu0 * np.exp(-Ea_effective / (self.k_B * temp)) * pf_factor
            self.trap_emission_time = 1.0 / emission_rate

            
            strain_speedup = np.exp(delta_Ea_strain / (self.k_B * temp))
            tet_speedup = np.exp(delta_Ea_TET / (self.k_B * temp))
            total_speedup = strain_speedup * tet_speedup

            
            # Trapped electrons
            area_cm2 = (width * 1e-4) * (height * 1e-4)
            Ea_window = 1.0
            interface_trapped = Dit * area_cm2 * Ea_window
            total_thickness_cm = sum(layer_thicknesses) * 1e-7
            volume_cm3 = area_cm2 * total_thickness_cm
            bulk_trapped = N_bulk * volume_cm3
            total_trapped = interface_trapped + bulk_trapped
            
            # ------------------------------
            # REAL TRAP DYNAMICS ADDITION
            # ------------------------------

            # --- COMSOL CALIBRATION MODE ---
            # --- STACK-DEPENDENT TRAP DENSITY ---
            # Use same Nt as COMSOL (1e24 m^-3)
            # Use COMSOL-scale trap density directly (surface equivalent)
            nt_initial = 1e22
            nt_final = nt_initial * np.exp(-frame_time / self.trap_emission_time)
            self.delta_nt = nt_final - nt_initial
            self.initial_slope = -nt_initial / self.trap_emission_time


            
            # Image lag
            F_emit = 1 - np.exp(-frame_time / self.trap_emission_time)
            trapped_fraction = total_trapped / self.stored_electrons if self.stored_electrons > 0 else 0
            self.image_lag = trapped_fraction * (1 - F_emit) * 100
            
            # ML prediction
            self.defect_density = min(self.image_lag / 5.0, 1.0)
            
            # Display results
            self.display_results(C_fF, cap_density, self.stored_electrons, voltage,
                                layer_materials, layer_thicknesses, capacitances,
                                width, height, fps, frame_time, interface_trapped, bulk_trapped,
                                total_trapped, Ea, Ea_effective, strain, strain_speedup,
                                tet_speedup, total_speedup)
            
            # Generate plots
            self.plot_defect_map()
            self.plot_band_diagram()
            
            self.plot_trap_emission(Ea, Ea_effective, temp, strain, tet_speedup, strain_speedup, total_speedup)
            self.plot_stack_structure(layer_materials, layer_thicknesses)
            
            self.statusBar().showMessage("Calculation complete")
            if hasattr(self, "mim3d_ax"):
                self.update_3d_mim_view()
        except Exception as e:
            QMessageBox.critical(self, "Calculation Error", str(e))
            self.statusBar().showMessage("Error in calculation")
    
    def display_results(self, C_fF, cap_density, stored_electrons, voltage,
                       layer_materials, layer_thicknesses, capacitances,
                       width, height, fps, frame_time, interface_trapped, bulk_trapped,
                       total_trapped, Ea, Ea_effective, strain, strain_speedup,
                       tet_speedup, total_speedup):
        
        """Display calculation results - ALL WHITE TEXT"""
        
        cap_results = f"""
CAPACITANCE ANALYSIS:
{'='*60}
Total Capacitance: {C_fF:.2f} fF
Capacitance Density: {cap_density:.2f} fF/µm²
Stored Electrons (@ {voltage}V): {stored_electrons:.2e}

LAYER-BY-LAYER BREAKDOWN:
{'-'*60}
"""
        for i, (mat, thick, cap) in enumerate(zip(layer_materials, layer_thicknesses, capacitances)):
            cap_pF = cap * 1e12
            cap_results += f"Layer {i+1} ({mat}, {thick} nm): {cap_pF:.3f} pF\n"
        
        cap_results += f"""
STACK GEOMETRY:
{'-'*60}
Pixel Area: {width} × {height} µm²
Total Thickness: {sum(layer_thicknesses)} nm

TRAP DYNAMICS:
{'-'*60}
Trap Activation Energy (Ea): {Ea} eV
Effective Ea (with strain): {Ea_effective:.3f} eV
Trap Emission Time (τ): {self.trap_emission_time*1000:.3f} ms

Interface Traps: {interface_trapped:.2e}
Bulk Traps: {bulk_trapped:.2e}
Total Traps: {total_trapped:.2e}

Trapped Fraction: {(total_trapped/self.stored_electrons*100):.2f}%

PERFORMANCE METRICS:
{'-'*60}
Image Lag: {self.image_lag:.3f}%
Frame Rate: {fps} fps
Speedup Factor: {total_speedup:.1f}x (Strain: {strain_speedup:.1f}x, TET: {tet_speedup:.1f}x)
Trap Δn_t: {self.delta_nt:.2e}
Initial dn_t/dt: {self.initial_slope:.2e} s^-1

STATUS:
{'='*60}
"""
        
        if cap_density >= 15 and self.image_lag <= 0.5:
            cap_results += "✓ EXCELLENT - Meets all targets"
        elif cap_density >= 15 and self.image_lag <= 2.0:
            cap_results += "✓ GOOD - Capacitance good, lag acceptable"
        else:
            cap_results += "✗ NEEDS OPTIMIZATION - Check layer thickness"
        
        self.cap_results_text.setText(cap_results)
        
        # Summary status
        summary = f"""
✓ Performance Summary

Cap Density: {cap_density:.2f} fF/µm² {'✓' if cap_density >= 15 else '✗'}
Lag: {self.image_lag:.3f}% {'✓' if self.image_lag <= 0.5 else '✗'}
Trap τ: {self.trap_emission_time*1000:.2f} ms
Speedup: {total_speedup:.1f}x

Strain: {strain}%
TET: {'ON' if tet_speedup > 1 else 'OFF'}
"""
        
        self.status_summary.setText(summary)
    
    def plot_defect_map(self):
        """Plot defect map"""
        self.defect_canvas.figure.clear()
        ax = self.defect_canvas.figure.add_subplot(111)
        
        x = np.linspace(0, 100, 100)
        y = np.linspace(0, 100, 100)
        X, Y = np.meshgrid(x, y)
        
        ml_intensity = np.sqrt(abs(self.current_E_field)) / 1e5

        cx, cy = 50, 50
        total_thickness = sum(self.current_thicknesses)  # store during calculation
        sigma = 5 + total_thickness * 3 + self.current_strain * 10


        Z = ml_intensity * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma ** 2))
        
        im = ax.contourf(X, Y, Z, levels=20, cmap='hot')
        ax.set_xlabel('Position X (nm)', color='#000000', fontsize=11, fontweight='bold')
        ax.set_ylabel('Position Y (nm)', color='#000000', fontsize=11, fontweight='bold')
        ax.set_title(f'Defect Map - {("RISK" if self.defect_density > 0.5 else "GOOD")}\nProb: {self.defect_density:.1%}', 
                    color='#000000', fontweight='bold', fontsize=12)
        ax.set_facecolor('#faf5ff')
        ax.tick_params(colors='#000000', labelsize=10)
        
        cbar = self.defect_canvas.figure.colorbar(im, ax=ax)
        cbar.set_label('ML Defect', color='#000000', fontsize=10)
        cbar.ax.tick_params(colors='#000000')
        
        self.defect_canvas.draw()
    
    def plot_band_diagram(self):
        """Plot energy band diagram"""
        self.band_canvas.figure.clear()
        ax = self.band_canvas.figure.add_subplot(111)
        
        x = np.linspace(0, 15, 100)
        
        Ec_Si = np.where(x < 5, 0, np.nan)
        Ev_Si = np.where(x < 5, -1.12, np.nan)
        # Barrier lowering relative to intrinsic Ea = 0.5 eV
        intrinsic_Ea = 0.5
        barrier_reduction = intrinsic_Ea - self.current_Ea_eff

        # Convert to visual shift scale (amplify slightly for visibility)
        visual_shift = barrier_reduction * 4.0

        Ec_HK = np.where((x >= 5) & (x <= 10), 3.5 - visual_shift, np.nan)
        Ev_HK = np.where((x >= 5) & (x <= 10), -2.0 - visual_shift, np.nan)

        Ef_gate = np.where(x > 10, 1.5, np.nan)
        
        ax.plot(x, Ec_Si, 'b-', linewidth=2.5, label='Si Cond')
        ax.plot(x, Ev_Si, 'b--', linewidth=2.5, label='Si Val')
        ax.plot(x, Ec_HK, 'r-', linewidth=2.5, label='HK Cond')
        ax.plot(x, Ev_HK, 'r--', linewidth=2.5, label='HK Val')
        ax.plot(x, Ef_gate, 'g-', linewidth=2.5, label='Gate Fermi')
        
        for pos, energy in zip([6, 7, 8.5], [0.3, 1.0, 2.5]):
            ax.scatter([pos], [energy], s=100, c='yellow', marker='o', edgecolors='white', linewidths=2, zorder=10)
        
        ax.set_xlabel('Position (nm)', color='#2e1065', fontsize=11, fontweight='bold')
        ax.set_ylabel('Energy (eV)', color='#2e1065', fontsize=11, fontweight='bold')
        ax.set_title('Energy Band Diagram', color='#2e1065', fontweight='bold', fontsize=12)
        ax.set_facecolor('#faf5ff')
        ax.tick_params(colors='#000000', labelsize=10)
        ax.legend(facecolor='#2e1065', edgecolor='#555555', labelcolor='#2e1065', fontsize=9)
        ax.grid(True, alpha=0.2, color='#555555')
        
        self.band_canvas.draw()
    
    def plot_image_lag(self, fps, frame_time):
        """Plot image lag decay"""
        self.lag_canvas.figure.clear()
        ax = self.lag_canvas.figure.add_subplot(111)
        
        frames = np.arange(0, 10, 1)
        lag_decay = self.image_lag * np.exp(-frames * frame_time / (self.trap_emission_time + 1e-10))
        
        bars = ax.bar(frames, lag_decay, color='#00e676', alpha=0.7, edgecolor='white', linewidth=1.5)
        
        for i, bar in enumerate(bars):
            if lag_decay[i] > 2:
                bar.set_color('#ff5252')
            elif lag_decay[i] > 0.5:
                bar.set_color('#ffab00')
        
        ax.axhline(0.5, color='#00e676', linestyle='--', linewidth=2, label='Excellent')
        ax.axhline(2.0, color='#ffab00', linestyle='--', linewidth=2, label='Accept')
        
        ax.set_xlabel('Frame Number', color='#000000', fontsize=11, fontweight='bold')
        ax.set_ylabel('Lag (%)', color='#000000', fontsize=11, fontweight='bold')
        ax.set_title(f'Lag Analysis\n{fps}fps, τ={self.trap_emission_time*1e3:.1f}ms', 
                    color='#000000', fontweight='bold', fontsize=12)
        ax.set_facecolor('#2a2a2a')
        ax.tick_params(colors='#000000', labelsize=10)
        ax.legend(facecolor='#2a2a2a', edgecolor='#555555', labelcolor='#000000', fontsize=9)
        ax.grid(True, alpha=0.2, color='#555555', axis='y')
        
        self.lag_canvas.draw()
    
    def plot_trap_emission(self, Ea_orig, Ea_eff, temp, strain, tet_sp, strain_sp, total_sp):
        """Plot trap emission dynamics"""
        self.emission_canvas.figure.clear()
        ax = self.emission_canvas.figure.add_subplot(111)
        
        t = np.logspace(-6, 1, 500)
        
        tau_baseline = 1 / (self.nu0 * np.exp(-Ea_orig / (self.k_B * temp)))
        emit_baseline = np.exp(-t / tau_baseline) * 100
        
        tau_combined = tau_baseline / total_sp
        emit_combined = np.exp(-t / tau_combined) * 100
        
        ax.semilogx(t * 1e3, emit_baseline, 'r-', linewidth=2.5, label=f'Baseline ({tau_baseline*1e3:.1f}ms)')
        ax.semilogx(t * 1e3, emit_combined, 'lime', linewidth=3, label=f'Optimized ({total_sp:.0f}x)')
        ax.axhline(1, color='red', linestyle='--', linewidth=1.5, alpha=0.5)
        
        ax.set_xlabel('Time (ms)', color='#000000', fontsize=11, fontweight='bold')
        ax.set_ylabel('Trapped Charge (%)', color='#000000', fontsize=11, fontweight='bold')
        ax.set_title(f'Trap Emission\nEa={Ea_orig}eV, T={temp}K, Strain={strain}%', 
                    color='#000000', fontweight='bold', fontsize=12)
        ax.set_facecolor('#2a2a2a')
        ax.tick_params(colors='#000000', labelsize=10)
        ax.legend(facecolor='#2a2a2a', edgecolor='#555555', labelcolor='#000000', fontsize=9)
        ax.grid(True, alpha=0.2, color='#555555')
        
        self.emission_canvas.draw()
    
    def plot_stack_structure(self, materials, thicknesses):
        """Plot stack structure with real thickness scaling"""

        self.viz_canvas.figure.clear()
        ax = self.viz_canvas.figure.add_subplot(111)

        # ----- CONSTANTS -----
        bottom_electrode_nm = 50
        top_electrode_nm = 50

        # Total thickness including electrodes
        total_nm = bottom_electrode_nm + sum(thicknesses) + top_electrode_nm

        # Scale factor to fit nicely in window
        plot_height = 300
        scale = plot_height / total_nm

        # ----- START PLOTTING -----
        y_pos = 0
        layers = []
        colors = []
        labels = []

        # Bottom Electrode (Fixed 50 nm)
        layers.append((y_pos, bottom_electrode_nm * scale))
        colors.append('#616161')
        labels.append(f'Bottom Electrode\n50 nm')
        y_pos += bottom_electrode_nm * scale

        # Dielectric Layers
        material_colors = ['#42a5f5', '#ef5350', '#66BB6A', '#AB47BC',
                        '#FFA726', '#29B6F6', '#EC407A', '#8D6E63']

        for i, (mat, thick) in enumerate(zip(materials, thicknesses)):
            height = thick * scale
            layers.append((y_pos, height))
            colors.append(material_colors[i % len(material_colors)])
            labels.append(f'{mat}\n{thick:.2f} nm')
            y_pos += height

        # Top Electrode (Fixed 50 nm)
        layers.append((y_pos, top_electrode_nm * scale))
        colors.append('#616161')
        labels.append(f'Top Electrode\n50 nm')

        # ----- DRAW RECTANGLES -----
        for i, (start, height) in enumerate(layers):
            rect = plt.Rectangle((10, start), 80, height,
                                facecolor=colors[i],
                                edgecolor='white',
                                linewidth=2)
            ax.add_patch(rect)

            mid = start + height / 2
            ax.text(50, mid, labels[i],
                    ha='center',
                    va='center',
                    color='white',
                    fontsize=9,
                    fontweight='bold')

        ax.set_xlim(0, 100)
        ax.set_ylim(0, plot_height)
        ax.set_xticks([])
        ax.set_ylabel('Relative Thickness (scaled from nm)',
                    color='white',
                    fontsize=11,
                    fontweight='bold')
        ax.set_title('Stack Structure (True Thickness Scaling)',
                    color='white',
                    fontweight='bold',
                    fontsize=12)
        ax.set_facecolor('#2a2a2a')
        ax.tick_params(colors='white')
        ax.grid(False)

        self.viz_canvas.draw()



# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = LOFICUltimateAnalyzer()
    window.show()
    sys.exit(app.exec_())
