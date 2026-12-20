from ursina import *
import random

app = Ursina()

# Pengaturan Jendela
window.title = "Modern 3D Rubik's Cube Simulator"
window.borderless = False
window.exit_button.visible = False
window.fps_counter.enabled = False

# Latar belakang gelap elegan
Sky(color=color.rgb(30, 30, 35))

# Tambahkan Pencahayaan agar warna Rubik terlihat jelas
DirectionalLight(y=2, z=3, shadows=True, rotation=(45, 45, 0))
AmbientLight(color=color.rgba(150, 150, 150, 255))

# --- PANEL UI UTAMA (MODERN DASHBOARD) ---
ui_panel = Entity(
    parent=camera.ui,
    model='quad',
    color=color.rgba(45, 45, 55, 230),
    scale=(0.35, 0.92),
    position=(-0.68, 0)
)

# Judul Dashboard
Text(
    parent=ui_panel,
    text="RUBIK'S CUBE 3D",
    position=(-0.38, 0.42),
    scale=1.3,
    color=color.yellow
)

# Indikator Status
status_text = Text(
    parent=ui_panel,
    text="Status: Siap Dimainkan",
    position=(-0.38, 0.33),
    scale=0.8,
    color=color.lime
)

# Teks Panduan Kontrol
Text(
    parent=ui_panel,
    text="KONTROL KEYBOARD:\n\n"
         "• R / Shift+R : Putar Sisi Kanan\n"
         "• L / Shift+L : Putar Sisi Kiri\n"
         "• U / Shift+U : Putar Sisi Atas\n"
         "• D / Shift+D : Putar Sisi Bawah\n"
         "• F / Shift+F : Putar Sisi Depan\n"
         "• B / Shift+B : Putar Sisi Belakang\n\n"
         "• KLIK & GESER MOUSE:\n   Putar Kamera 3D",
    position=(-0.38, 0.18),
    scale=0.7,
    color=color.light_gray
)

# --- MEMBUAT STRUKTUR 3D RUBIK REALISTIS ---
cubies = []
for x in range(-1, 2):
    for y in range(-1, 2):
        for z in range(-1, 2):
            # Basis kubus kecil warna abu-abu gelap
            c = Entity(model='cube', position=(x, y, z), scale=0.92, color=color.dark_gray)
            
            # Stiker warna menggunakan unlit=True agar warnanya cerah bersinar
            if x == 1:  Entity(parent=c, model='quad', color=color.red, position=(0.5, 0, 0), rotation=(0, 90, 0), scale=0.9, unlit=True)
            if x == -1: Entity(parent=c, model='quad', color=color.rgb(255, 140, 0), position=(-0.5, 0, 0), rotation=(0, -90, 0), scale=0.9, unlit=True)
            if y == 1:  Entity(parent=c, model='quad', color=color.white, position=(0, 0.5, 0), rotation=(90, 0, 0), scale=0.9, unlit=True)
            if y == -1: Entity(parent=c, model='quad', color=color.yellow, position=(0, -0.5, 0), rotation=(-90, 0, 0), scale=0.9, unlit=True)
            if z == 1:  Entity(parent=c, model='quad', color=color.blue, position=(0, 0, 0.5), rotation=(0, 0, 0), scale=0.9, unlit=True)
            if z == -1: Entity(parent=c, model='quad', color=color.green, position=(0, 0, -0.5), rotation=(0, 180, 0), scale=0.9, unlit=True)
            
            cubies.append(c)

pivot = Entity()
is_animating = False

def rotate_side(axis, index, direction):
    """Fungsi rotasi lapis sisi dengan pengaman animasi"""
    global is_animating
    if is_animating:
        return
    is_animating = True
    status_text.text = "Status: Memutar..."
    status_text.color = color.orange

    pivot.rotation = 0
    pivot.position = (0, 0, 0)
    
    selected_cubies = []
    for c in cubies:
        if axis == 'x' and round(c.x) == index:
            selected_cubies.append(c)
        elif axis == 'y' and round(c.y) == index:
            selected_cubies.append(c)
        elif axis == 'z' and round(c.z) == index:
            selected_cubies.append(c)
    
    for c in selected_cubies:
        c.parent = pivot
    
    speed = 0.12
    if axis == 'x':
        pivot.animate_rotation_x(pivot.rotation_x + 90 * direction, duration=speed)
    elif axis == 'y':
        pivot.animate_rotation_y(pivot.rotation_y + 90 * direction, duration=speed)
    elif axis == 'z':
        pivot.animate_rotation_z(pivot.rotation_z + 90 * direction, duration=speed)
    
    def clear_pivot():
        global is_animating
        for c in selected_cubies:
            c.world_parent = scene
            c.position = (round(c.x), round(c.y), round(c.z))
            c.rotation = (
                round(c.rotation_x / 90) * 90,
                round(c.rotation_y / 90) * 90,
                round(c.rotation_z / 90) * 90
            )
        pivot.rotation = (0, 0, 0)
        is_animating = False
        status_text.text = "Status: Siap Dimainkan"
        status_text.color = color.lime

    invoke(clear_pivot, delay=speed + 0.03)

def scramble_cube():
    """Mengacak Rubik secara otomatis"""
    status_text.text = "Status: Mengacak..."
    status_text.color = color.yellow
    moves = [
        ('x', 1, 1), ('x', 1, -1), ('x', -1, 1), ('x', -1, -1),
        ('y', 1, 1), ('y', 1, -1), ('y', -1, 1), ('y', -1, -1),
        ('z', 1, 1), ('z', 1, -1), ('z', -1, 1), ('z', -1, -1)
    ]
    for i in range(12):
        invoke(lambda: execute_random_move(moves), delay=i * 0.15)

def execute_random_move(moves):
    axis, idx, dir_val = random.choice(moves)
    rotate_side(axis, idx, dir_val)

def input(key):
    """Mapping tombol keyboard untuk memutar sisi Rubik"""
    if key == 'r': rotate_side('x', 1, 1)
    elif key == 'R' or key == 'shift+r': rotate_side('x', 1, -1)
    elif key == 'l': rotate_side('x', -1, -1)
    elif key == 'L' or key == 'shift+l': rotate_side('x', -1, 1)
    elif key == 'u': rotate_side('y', 1, 1)
    elif key == 'U' or key == 'shift+u': rotate_side('y', 1, -1)
    elif key == 'd': rotate_side('y', -1, -1)
    elif key == 'D' or key == 'shift+d': rotate_side('y', -1, 1)
    elif key == 'f': rotate_side('z', -1, 1)
    elif key == 'F' or key == 'shift+f': rotate_side('z', -1, -1)
    elif key == 'b': rotate_side('z', 1, -1)
    elif key == 'B' or key == 'shift+b': rotate_side('z', 1, 1)
    elif key == 'space': scramble_cube()

# Tombol Interaktif Modern di UI
Button(
    parent=ui_panel,
    text='ACAK (SCRAMBLE)',
    color=color.rgb(210, 50, 50),
    highlight_color=color.rgb(240, 70, 70),
    scale=(0.78, 0.07),
    position=(0, -0.38),
    text_scale=0.6,
    on_click=scramble_cube
)

# Kamera untuk memutar sudut pandang 3D dengan mouse
EditorCamera()

app.run()