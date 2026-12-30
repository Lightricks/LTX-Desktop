import bpy
import math
import os
import random
from mathutils import Vector


random.seed(12)


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (
        bpy.data.meshes,
        bpy.data.curves,
        bpy.data.cameras,
        bpy.data.lights,
        bpy.data.materials,
    ):
        for datablock in list(datablocks):
            if datablock.users == 0:
                datablocks.remove(datablock)


def make_material(name, color, roughness=0.55, metallic=0.0, emission=None, alpha=1.0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color[:3], alpha)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color[:3], alpha)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Alpha"].default_value = alpha
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*emission[:3], 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission[3] if len(emission) > 3 else 5.0
    if alpha < 1.0:
        mat.blend_method = "BLEND"
        mat.show_transparent_back = False
    return mat


def cube(name, location, scale, material, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        modifier = obj.modifiers.new("Soft edges", "BEVEL")
        modifier.width = bevel
        modifier.segments = 2
    obj.data.materials.append(material)
    return obj


def sphere(name, location, radius, material, segments=24, rings=12):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=segments, ring_count=rings, radius=radius, location=location
    )
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(material)
    bpy.ops.object.shade_smooth()
    return obj


def cylinder(name, location, radius, depth, material, vertices=16, rotation=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=vertices, radius=radius, depth=depth, location=location, rotation=rotation
    )
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(material)
    bpy.ops.object.shade_smooth()
    return obj


def torus(name, location, major_radius, minor_radius, material, rotation=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_torus_add(
        major_radius=major_radius,
        minor_radius=minor_radius,
        major_segments=64,
        minor_segments=12,
        location=location,
        rotation=rotation,
    )
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(material)
    bpy.ops.object.shade_smooth()
    return obj


def look_at(obj, target):
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


clear_scene()

scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.frame_start = 1
scene.frame_end = 240
scene.render.fps = 24
scene.view_settings.look = "AgX - Medium High Contrast"

world = bpy.data.worlds.new("Evening Sky")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.018, 0.025, 0.075, 1.0)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.22

grass = make_material("Wet grass", (0.055, 0.12, 0.05), roughness=0.85)
grass_dark = make_material("Dark grass", (0.025, 0.065, 0.025), roughness=0.9)
soil = make_material("Dark soil", (0.12, 0.075, 0.04), roughness=1.0)
road_mat = make_material("Road", (0.07, 0.075, 0.082), roughness=0.7)
house_mat = make_material("House plaster", (0.55, 0.50, 0.40), roughness=0.8)
roof_mat = make_material("Roof", (0.12, 0.10, 0.09), roughness=0.75)
wood = make_material("Wood", (0.28, 0.12, 0.045), roughness=0.9)
window_mat = make_material("Warm windows", (1.0, 0.48, 0.12), roughness=0.25, emission=(1.0, 0.28, 0.05, 3.0))
cloth = make_material("Jacket", (0.16, 0.28, 0.38), roughness=0.65)
pants = make_material("Trousers", (0.055, 0.065, 0.08), roughness=0.75)
skin = make_material("Skin", (0.52, 0.31, 0.20), roughness=0.75)
hair = make_material("Hair", (0.035, 0.018, 0.012), roughness=0.8)
city_mat = make_material("Distant buildings", (0.055, 0.07, 0.09), roughness=0.8)
city_light = make_material("City lights", (1.0, 0.31, 0.10), roughness=0.3, emission=(1.0, 0.18, 0.04, 2.5))
meteor_hot = make_material("Meteor core", (1.0, 0.38, 0.055), roughness=0.15, emission=(1.0, 0.07, 0.01, 18.0))
meteor_cold = make_material("Meteor rock", (0.10, 0.045, 0.025), roughness=0.9)
fire = make_material("Fire", (1.0, 0.12, 0.015), roughness=0.2, emission=(1.0, 0.025, 0.005, 24.0), alpha=0.9)
smoke = make_material("Smoke", (0.04, 0.035, 0.032), roughness=1.0, alpha=0.42)

# Sunset hill: a low-poly mesh with a broad, curved top.
grid_size = 40
step = 1.0
vertices = []
for ix in range(grid_size):
    x = (ix - grid_size / 2) * step
    for iy in range(grid_size):
        y = (iy - grid_size / 2) * step
        hill = 4.2 - 0.012 * x * x - 0.010 * y * y
        ridge = 0.35 * math.sin(x * 0.42) + 0.22 * math.sin(y * 0.31)
        z = max(-1.2, hill + ridge)
        vertices.append((x, y, z))
faces = []
for ix in range(grid_size - 1):
    for iy in range(grid_size - 1):
        a = ix * grid_size + iy
        faces.append((a, a + 1, a + grid_size + 1, a + grid_size))
mesh = bpy.data.meshes.new("Hill mesh")
mesh.from_pydata(vertices, [], faces)
mesh.update()
hill_obj = bpy.data.objects.new("Hill", mesh)
bpy.context.collection.objects.link(hill_obj)
hill_obj.data.materials.append(grass)

# Dirt path running from the foreground to the house.
cube("Hill road", (0.0, -5.5, 4.15), (4.2, 14.0, 0.055), road_mat)

# House on the right side of the hill.
cube("House", (7.2, 5.5, 5.8), (7.0, 5.5, 3.8), house_mat, bevel=0.12)
cube("House roof", (7.2, 5.5, 8.05), (7.8, 6.3, 0.28), roof_mat, bevel=0.08)
cube("Door", (7.2, 2.69, 5.9), (1.25, 0.12, 2.45), wood, bevel=0.05)
cube("Door window", (7.2, 2.61, 6.65), (0.62, 0.05, 0.48), window_mat, bevel=0.04)
for wx in (4.9, 9.5):
    cube("Window", (wx, 2.64, 6.45), (1.15, 0.08, 1.15), window_mat, bevel=0.05)

# Chimney.
cube("Chimney", (9.7, 7.0, 8.5), (0.75, 0.75, 1.8), roof_mat)

# Distinct tree beside the house.
trunk = cylinder("Falling tree trunk", (4.2, 5.7, 6.6), 0.32, 4.2, wood, vertices=12)
trunk.rotation_euler = (0.0, math.radians(-8), math.radians(-4))
tree_root = bpy.data.objects.new("Falling tree pivot", None)
bpy.context.collection.objects.link(tree_root)
tree_root.location = (4.2, 5.7, 4.65)
trunk.parent = tree_root
trunk.location = (0.0, 0.0, 1.95)
for i, (offset, radius) in enumerate([
    ((-0.35, 0.0, 3.65), 1.25),
    ((0.45, 0.15, 3.9), 1.12),
    ((0.0, -0.45, 4.55), 1.35),
]):
    crown = sphere(f"Tree crown {i}", (4.2 + offset[0], 5.7 + offset[1], offset[2]), radius, grass_dark, 16, 8)
    crown.parent = tree_root
    crown.location = (offset[0], offset[1], offset[2] - 4.65)

# City skyline far beyond the hill.
for row in range(3):
    for i in range(14):
        x = -22.0 + i * 3.3
        y = -23.0 + row * 2.2
        h = random.uniform(3.0, 9.0)
        width = random.uniform(1.4, 2.4)
        building = cube("City building", (x, y, h / 2 - 1.0), (width, width, h), city_mat)
        if i % 3 == 0:
            sphere(
                "City light",
                (x, y + width * 0.51, h * 0.55),
                0.11,
                city_light,
                8,
                4,
            )

# Road poles and fence.
for i in range(5):
    y = -11.0 + i * 3.2
    cylinder("Fence post", (2.0, y, 3.8), 0.07, 1.4, wood, 8)

# Human character.
person = bpy.data.objects.new("Person root", None)
bpy.context.collection.objects.link(person)
person.location = (-3.5, -9.5, 4.55)

torso = cube("Person torso", (0.0, 0.0, 1.55), (0.82, 0.42, 1.25), cloth, bevel=0.12)
torso.parent = person
head = sphere("Person head", (0.0, 0.0, 2.55), 0.38, skin, 20, 10)
head.parent = person
hair_obj = sphere("Person hair", (0.0, 0.02, 2.79), 0.39, hair, 16, 8)
hair_obj.scale.z = 0.35
hair_obj.parent = person

left_arm = cube("Left arm", (-0.58, 0.0, 1.55), (0.22, 0.22, 1.25), cloth, bevel=0.08)
right_arm = cube("Right arm", (0.58, 0.0, 1.55), (0.22, 0.22, 1.25), cloth, bevel=0.08)
left_leg = cube("Left leg", (-0.24, 0.0, 0.65), (0.28, 0.32, 1.15), pants, bevel=0.08)
right_leg = cube("Right leg", (0.24, 0.0, 0.65), (0.28, 0.32, 1.15), pants, bevel=0.08)
for obj in (left_arm, right_arm, left_leg, right_leg):
    obj.parent = person

# Meteor and fiery trail.
meteor = sphere("Meteor", (-12.0, 5.0, 22.0), 1.0, meteor_cold, 24, 12)
meteor_core = sphere("Meteor glow", (-12.0, 5.0, 22.0), 1.18, meteor_hot, 16, 8)
meteor_core.parent = meteor
trail = []
for i in range(7):
    radius = 0.35 + i * 0.12
    p = sphere(
        f"Meteor trail {i}",
        (-12.0 - i * 0.9, 5.0 + i * 0.35, 22.0 + i * 1.15),
        radius,
        fire,
        12,
        6,
    )
    p.scale.z = 1.8
    p.parent = meteor
    trail.append(p)

# Explosion location and hidden-before-impact effects.
explosion_location = (2.8, 1.2, 7.0)
explosion_core = sphere("Explosion core", explosion_location, 0.15, meteor_hot, 24, 12)
explosion_core.hide_render = True
explosion_core.hide_viewport = True
shockwave = torus("Shockwave", explosion_location, 0.5, 0.12, fire)
shockwave.rotation_euler.x = math.radians(90)
shockwave.hide_render = True
shockwave.hide_viewport = True

smoke_spheres = []
for i in range(16):
    angle = 2 * math.pi * i / 16
    radius = random.uniform(0.8, 2.6)
    p = sphere(
        f"Debris smoke {i}",
        (
            explosion_location[0] + math.cos(angle) * radius,
            explosion_location[1] + math.sin(angle) * radius,
            explosion_location[2] + random.uniform(-0.2, 1.2),
        ),
        random.uniform(0.25, 0.7),
        smoke,
        12,
        6,
    )
    p.hide_render = True
    p.hide_viewport = True
    smoke_spheres.append(p)

# Lighting.
sun = bpy.data.lights.new("Sunset sun", "SUN")
sun_obj = bpy.data.objects.new("Sunset sun", sun)
bpy.context.collection.objects.link(sun_obj)
sun_obj.location = (-12.0, -18.0, 20.0)
sun.energy = 3.0
sun.color = (1.0, 0.42, 0.16)
look_at(sun_obj, Vector((0.0, 0.0, 4.0)))

key = bpy.data.lights.new("Meteor glow light", "POINT")
key_obj = bpy.data.objects.new("Meteor glow light", key)
bpy.context.collection.objects.link(key_obj)
key_obj.location = meteor.location
key.energy = 1800
key.color = (1.0, 0.16, 0.035)
key.shadow_soft_size = 3.0

# Camera.
bpy.ops.object.camera_add(location=(17.5, -24.0, 15.5))
camera = bpy.context.object
camera.name = "Main camera"
camera.data.lens = 42
look_at(camera, Vector((1.0, -1.0, 6.2)))
scene.camera = camera

# Animation: meteor falls, person notices and runs, tree and house react at impact.
def keyloc(obj, frame, value):
    obj.location = value
    obj.keyframe_insert(data_path="location", frame=frame)


for frame in (1, 95, 120):
    meteor.hide_render = False

meteor.location = (-12.0, 5.0, 22.0)
meteor.keyframe_insert("location", frame=1)
meteor.location = (-3.0, 2.0, 12.5)
meteor.keyframe_insert("location", frame=75)
meteor.location = explosion_location
meteor.keyframe_insert("location", frame=115)

person.location = (-3.5, -9.5, 4.55)
person.rotation_euler.z = math.radians(8)
person.keyframe_insert("location", frame=1)
person.keyframe_insert("rotation_euler", frame=1)
person.location = (-3.5, -9.5, 4.55)
person.keyframe_insert("location", frame=70)
person.location = (-1.6, -5.2, 4.35)
person.keyframe_insert("location", frame=118)
person.location = (1.4, -1.2, 4.25)
person.keyframe_insert("location", frame=150)
person.location = (4.0, 2.0, 4.3)
person.keyframe_insert("location", frame=180)
person.location = (6.2, 4.0, 4.7)
person.keyframe_insert("location", frame=215)

# Running pose animation.
for frame in range(1, 241, 8):
    phase = (frame / 8) % 2
    swing = math.sin(frame * 0.32) * 0.55
    left_arm.rotation_euler.x = swing
    right_arm.rotation_euler.x = -swing
    left_leg.rotation_euler.x = -swing
    right_leg.rotation_euler.x = swing
    person.rotation_euler.z = math.radians(8)
    left_arm.keyframe_insert("rotation_euler", frame=frame)
    right_arm.keyframe_insert("rotation_euler", frame=frame)
    left_leg.keyframe_insert("rotation_euler", frame=frame)
    right_leg.keyframe_insert("rotation_euler", frame=frame)

# Meteor impact and reveal effects at frame 116.
for frame in (1, 115):
    meteor.hide_render = False
    meteor.keyframe_insert("hide_render", frame=frame)
meteor.hide_render = True
meteor.keyframe_insert("hide_render", frame=116)

for obj in (explosion_core, shockwave, *smoke_spheres):
    obj.hide_render = True
    obj.hide_viewport = True
    obj.keyframe_insert("hide_render", frame=115)
    obj.hide_render = False
    obj.hide_viewport = False
    obj.keyframe_insert("hide_render", frame=116)
    obj.keyframe_insert("hide_viewport", frame=116)

explosion_core.scale = (1.0, 1.0, 1.0)
explosion_core.keyframe_insert("scale", frame=116)
explosion_core.scale = (12.0, 12.0, 12.0)
explosion_core.keyframe_insert("scale", frame=125)
explosion_core.scale = (25.0, 25.0, 25.0)
explosion_core.keyframe_insert("scale", frame=150)

shockwave.scale = (1.0, 1.0, 1.0)
shockwave.keyframe_insert("scale", frame=116)
shockwave.scale = (18.0, 18.0, 18.0)
shockwave.keyframe_insert("scale", frame=145)
shockwave.scale = (30.0, 30.0, 30.0)
shockwave.keyframe_insert("scale", frame=180)

for i, p in enumerate(smoke_spheres):
    p.scale = (1.0, 1.0, 1.0)
    p.keyframe_insert("scale", frame=116)
    p.location = p.location.copy()
    p.keyframe_insert("location", frame=116)
    angle = 2 * math.pi * i / len(smoke_spheres)
    p.location.x += math.cos(angle) * 5.0
    p.location.y += math.sin(angle) * 5.0
    p.location.z += 4.0
    p.scale = (3.0, 3.0, 3.0)
    p.keyframe_insert("location", frame=180)
    p.keyframe_insert("scale", frame=180)

# Tree bends and falls toward the impact side.
tree_root.location = (4.2, 5.7, 4.65)
tree_root.rotation_euler = (0.0, 0.0, 0.0)
tree_root.keyframe_insert("rotation_euler", frame=115)
tree_root.rotation_euler = (0.0, math.radians(-20), math.radians(-12))
tree_root.keyframe_insert("rotation_euler", frame=125)
tree_root.rotation_euler = (0.0, math.radians(-68), math.radians(-22))
tree_root.keyframe_insert("rotation_euler", frame=155)
tree_root.rotation_euler = (0.0, math.radians(-78), math.radians(-22))
tree_root.keyframe_insert("rotation_euler", frame=220)

# Camera shake around the impact.
camera.location = (17.5, -24.0, 15.5)
camera.keyframe_insert("location", frame=115)
for frame in (116, 119, 122, 125, 128, 132):
    amount = 0.32 if frame % 2 == 0 else -0.32
    camera.location = (17.5 + amount, -24.0 - amount, 15.5 + amount * 0.3)
    camera.keyframe_insert("location", frame=frame)
camera.location = (17.5, -24.0, 15.5)
camera.keyframe_insert("location", frame=135)

# Mild motion blur.
scene.render.image_settings.color_mode = "RGBA"
if hasattr(scene.eevee, "use_gtao"):
    scene.eevee.use_gtao = True
if hasattr(scene.eevee, "gtao_distance"):
    scene.eevee.gtao_distance = 3
if hasattr(scene.eevee, "gtao_factor"):
    scene.eevee.gtao_factor = 1.5
if hasattr(scene.eevee, "use_soft_shadows"):
    scene.eevee.use_soft_shadows = True
if hasattr(scene.eevee, "use_bloom"):
    scene.eevee.use_bloom = True
if hasattr(scene.eevee, "bloom_intensity"):
    scene.eevee.bloom_intensity = 0.09
if hasattr(scene.eevee, "taa_render_samples"):
    scene.eevee.taa_render_samples = 96

# Save .blend and render a representative preview frame.
blend_path = os.path.abspath("meteor_escape_scene.blend")
bpy.ops.wm.save_as_mainfile(filepath=blend_path)
scene.frame_set(116)
bpy.context.scene.render.filepath = os.path.abspath("meteor_escape_preview.png")
bpy.ops.render.render(write_still=True)

print("Saved scene:", blend_path)
