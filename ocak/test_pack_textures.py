"""Run from the checkout with python -m pytest ocak/test_pack_textures.py. Needs no build of the engine."""

import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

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
