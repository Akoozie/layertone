"""Blender hair-curves objects from strand arrays (hair.py output)."""
import bpy
import numpy as np


def strands(name, pts, radius, mat, collection="Piece"):
    N, K, _ = pts.shape
    cv = bpy.data.hair_curves.new(name)
    cv.add_curves([K] * N)
    cv.position_data.foreach_set("vector", np.ascontiguousarray(pts, np.float32).ravel())
    ra = cv.attributes.get("radius") or cv.attributes.new("radius", "FLOAT", "POINT")
    ra.data.foreach_set("value", np.ascontiguousarray(radius, np.float32).ravel())
    cv.set_types(type="CATMULL_ROM")
    cv.materials.append(mat)
    ob = bpy.data.objects.new(name, cv)
    col = bpy.data.collections.get(collection) or bpy.data.collections.new(collection)
    if col.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(col)
    col.objects.link(ob)
    return ob
