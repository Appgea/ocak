"""Run from the checkout with python -m pytest ocak/test_pack_textures.py. Needs no build of the engine."""

import base64
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import pack_textures as pack


def png(size=(8, 8)):
    file = io.BytesIO()
    Image.new('RGB', size, 'red').save(file, 'PNG')
    return file.getvalue()


def ktx2(levels):
    head = b'\xabKTX 20\xbb\r\n\x1a\n' + struct.pack('<9I', 146, 1, 8, 8, 0, 0, 1, len(levels), 2) + bytes(32)
    return head + b''.join(struct.pack('<3Q', 0, 5, size) for size in levels)


def model(images):
    # Names say the opposite of what the pictures are for.
    return {
        'asset': {'version': '2.0'},
        'images': images,
        'textures': [{'source': 2}, {'source': 1}, {'source': 0}],
        'materials': [{
            'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicRoughnessTexture': {'index': 1}},
            'occlusionTexture': {'index': 1}, 'normalTexture': {'index': 2},
        }],
    }


class PackTextures(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.folder = self.root / 'model'
        self.folder.mkdir()
        self.metas = []

    def engine(self, before, after, astc, exe):
        after.mkdir()
        for path in sorted(before.glob('*.png')):
            self.metas.append((path.name, (before / f'{path.name}.meta').read_text()))
            (after / path.name).write_bytes(ktx2([64, 16, 16, 16]))

    def write(self, size=(8, 8)):
        names = ['wall_BaseColor.png', 'wall orm.png', 'wall_Normal.png']
        for name in names:
            (self.folder / name).write_bytes(png(size))
        (self.folder / 'wall.gltf').write_text(json.dumps(model([{'uri': name.replace(' ', '%20')} for name in names])))

    def test_srgb_and_linear_come_from_the_material_not_the_name(self):
        uses = pack.roles(model([{}, {}, {}]))
        self.assertEqual(uses, {2: {'colour'}, 1: {'data'}, 0: {'normal'}})
        self.assertIn('is_srgb: true', pack.meta(uses[2]))
        self.assertIn('is_normal_map: false', pack.meta(uses[2]))
        self.assertIn('is_srgb: false', pack.meta(uses[1]))
        self.assertIn('is_normal_map: false', pack.meta(uses[1]))
        self.assertIn('is_srgb: false', pack.meta(uses[0]))
        self.assertIn('is_normal_map: true', pack.meta(uses[0]))
        self.assertIsNone(pack.meta({'colour', 'data'}))

    def test_textures_of_extensions_count(self):
        coat = {'KHR_materials_clearcoat': {'clearcoatNormalTexture': {'index': 0}}, 'KHR_materials_sheen': {'sheenColorTexture': {'index': 1}}}
        gltf = {'textures': [{'source': 0}, {'source': 1}], 'materials': [{'extensions': coat}]}
        self.assertEqual(pack.roles(gltf), {0: {'normal'}, 1: {'colour'}})

    def test_a_folder_is_copied_and_points_at_the_new_pictures(self):
        self.write()
        got = pack.pack(self.folder, self.root / 'out', run=self.engine)
        self.assertEqual(sorted(path.name for path in (self.root / 'out').iterdir()), ['wall orm.ktx2', 'wall.gltf', 'wall_BaseColor.ktx2', 'wall_Normal.ktx2'])
        gltf = json.loads((self.root / 'out' / 'wall.gltf').read_text())
        self.assertEqual([image['uri'] for image in gltf['images']], ['wall_BaseColor.ktx2', 'wall%20orm.ktx2', 'wall_Normal.ktx2'])
        self.assertTrue((self.folder / 'wall_Normal.png').exists())
        self.assertEqual((got['chip_old'], got['chip_mips'], got['chip_new']), (3 * 256, 3 * 340, 3 * 112))

    def test_a_glb_keeps_its_other_data(self):
        shape, picture = b'shapes!!', png()
        gltf = model([{'bufferView': 1, 'mimeType': 'image/png'}] * 3)
        gltf['textures'] = [{'source': 0}]
        gltf['materials'] = [{'normalTexture': {'index': 0}}]
        gltf['images'] = gltf['images'][:1]
        gltf['buffers'] = [{'byteLength': len(shape + picture)}]
        gltf['bufferViews'] = [{'buffer': 0, 'byteLength': len(shape)}, {'buffer': 0, 'byteOffset': len(shape), 'byteLength': len(picture)}]
        pack.write_glb(self.folder / 'a.glb', gltf, shape + picture, {})
        pack.pack(self.folder, self.root / 'out', run=self.engine)
        fresh, binary = pack.read_model(self.root / 'out' / 'a.glb')
        self.assertEqual(pack.view_bytes(fresh, 0, binary), shape)
        self.assertEqual(pack.view_bytes(fresh, 1, binary), ktx2([64, 16, 16, 16]))
        self.assertEqual(fresh['images'], [{'bufferView': 1, 'mimeType': 'image/ktx2'}])
        self.assertIn('is_normal_map: true', self.metas[0][1])

    def test_a_glb_with_external_images_keeps_geometry_and_resolves_every_reference(self):
        names = ['body.png', 'metal 1.png', 'paint.png']
        for name in names:
            (self.folder / name).write_bytes(png())
        scene = model([{'uri': name.replace(' ', '%20')} for name in names])
        scene['buffers'] = [{'byteLength': 12}]
        scene['bufferViews'] = [{'buffer': 0, 'byteLength': 12}]
        pack.write_glb(self.folder / 'hero.glb', scene, b'character123', {})
        _, old = pack.read_model(self.folder / 'hero.glb')
        out = self.root / 'out'
        pack.pack(self.folder, out, run=self.engine)
        result, buf = pack.read_model(out / 'hero.glb')
        self.assertEqual(buf, old)
        self.assertEqual([i['uri'] for i in result['images']], ['body.ktx2', 'metal%201.ktx2', 'paint.ktx2'])
        for image in result['images']:
            self.assertEqual(pack.image_bytes(result, image, out, buf), ktx2([64, 16, 16, 16]))

    def test_reserves_existing_files_for_inline_and_shared_pictures(self):
        inline = 'data:image/png;base64,' + base64.b64encode(png()).decode()
        scene = model([{'uri': 'tile.png'}, {'uri': inline}, {'uri': 'sign.png'}])
        (self.folder / 'wall.gltf').write_text(json.dumps(scene))
        (self.folder / 'sign.png').write_bytes(png())
        (self.folder / 'tile.png').write_bytes(png())
        for name in ('tile.ktx2', 'wall_1.ktx2'):
            (self.folder / name).write_bytes(ktx2([32]))
        out = self.root / 'out'
        got = pack.pack(self.folder, out, run=self.engine)
        for name in ('tile.ktx2', 'wall_1.ktx2'):
            self.assertEqual((out / name).read_bytes(), ktx2([32]))
        result, _ = pack.read_model(out / 'wall.gltf')
        self.assertEqual([i['uri'] for i in result['images']], ['tile.png', inline, 'sign.ktx2'])
        self.assertEqual(got['pictures'], 1)

    def test_shared_images_are_packed_once_and_unmodified_references_still_load(self):
        self.write()
        first = self.folder / 'wall.gltf'
        (self.folder / 'wall2.gltf').write_bytes(first.read_bytes())
        unused = {'asset': {'version': '2.0'}, 'images': [{'uri': 'wall%20orm.png'}]}
        (self.folder / 'unused.gltf').write_text(json.dumps(unused))
        out = self.root / 'out'
        with patch.object(pack, 'image_bytes', wraps=pack.image_bytes) as read:
            pack.pack(self.folder, out, run=self.engine)
        self.assertEqual(read.call_count, 3)
        self.assertEqual((out / 'wall.gltf').read_bytes(), (out / 'wall2.gltf').read_bytes())
        self.assertEqual(len(self.metas), 3)
        self.assertEqual((out / 'wall orm.png').read_bytes(), png())
        self.assertTrue((out / 'wall orm.ktx2').is_file())

    def test_a_glb_can_reference_an_image_in_a_separate_buffer(self):
        shape, picture = b'meshdata', png()
        scene = model([{'bufferView': 1, 'mimeType': 'image/png'}])
        scene['textures'] = [{'source': 0}]
        scene['materials'] = [{'normalTexture': {'index': 0}}]
        scene['buffers'] = [{'byteLength': len(shape)}, {'uri': 'other%20data.bin', 'byteLength': len(picture) + 4}]
        scene['bufferViews'] = [{'buffer': 0, 'byteLength': len(shape)},
                                {'buffer': 1, 'byteOffset': 4, 'byteLength': len(picture)}]
        payload = b'head' + picture
        (self.folder / 'other data.bin').write_bytes(payload)
        pack.write_glb(self.folder / 'hero.glb', scene, shape, {})
        out = self.root / 'out'
        pack.pack(self.folder, out, run=self.engine)
        result, buf = pack.read_model(out / 'hero.glb')
        self.assertEqual(pack.view_bytes(result, 0, buf), shape)
        self.assertEqual((out / 'other data.bin').read_bytes(), payload)
        self.assertEqual(pack.image_bytes(result, result['images'][0], out, buf), ktx2([64, 16, 16, 16]))

    def test_a_view_shared_by_colour_and_normal_images_keeps_its_pixels(self):
        picture = png()
        scene = model([{'bufferView': i, 'mimeType': 'image/png'} for i in (0, 1, 0)])
        scene['buffers'] = [{'byteLength': 2 * len(picture)}]
        scene['bufferViews'] = [{'buffer': 0, 'byteOffset': i * len(picture), 'byteLength': len(picture)} for i in range(2)]
        pack.write_glb(self.folder / 'hero.glb', scene, picture * 2, {})
        out = self.root / 'out'
        self.assertEqual(pack.pack(self.folder, out, run=self.engine)['pictures'], 1)
        result, buf = pack.read_model(out / 'hero.glb')
        self.assertEqual(pack.view_bytes(result, 0, buf), picture)
        self.assertEqual(pack.view_bytes(result, 1, buf), ktx2([64, 16, 16, 16]))
        self.assertEqual([im['mimeType'] for im in result['images']], ['image/png', 'image/ktx2', 'image/png'])

    def test_a_picture_that_is_not_whole_blocks_is_left(self):
        self.write((10, 8))
        with self.assertRaisesRegex(SystemExit, 'not whole blocks'):
            pack.pack(self.folder, self.root / 'out', run=self.engine)
        self.assertFalse((self.root / 'out').exists())

    def test_pictures_that_would_overwrite_another_or_leave_the_folder_are_left(self):
        (self.root / 'outside.png').write_bytes(png())
        uris = ['wood.png', 'wood.jpg', '../outside.png']
        for uri in uris[:2]:
            (self.folder / uri).write_bytes(png())
        (self.folder / 'wall.gltf').write_text(json.dumps(model([{'uri': uri} for uri in uris])))
        self.assertEqual(pack.pack(self.folder, self.root / 'out', run=self.engine)['pictures'], 1)
        left = [image['uri'] for image in json.loads((self.root / 'out' / 'wall.gltf').read_text())['images']]
        self.assertEqual(left.count('wood.ktx2'), 1)
        self.assertIn('../outside.png', left)
        self.assertTrue(all((self.root / 'out' / uri).exists() for uri in left))
        self.assertFalse((self.root / 'outside.ktx2').exists())

    def test_a_picture_the_engine_did_not_write_stops_it(self):
        self.write()
        with self.assertRaisesRegex(SystemExit, 'did not write'):
            pack.pack(self.folder, self.root / 'out', run=lambda before, after, astc, exe: after.mkdir())


if __name__ == '__main__':
    unittest.main()
