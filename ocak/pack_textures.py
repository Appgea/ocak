"""Compress the textures of glTF models into what a graphics chip reads directly.

    python ocak/pack_textures.py assets/models/FlightHelmet                  BC, for PCs
    python ocak/pack_textures.py assets/models/FlightHelmet --for phone      ASTC, for phones
    python ocak/pack_textures.py MODELS --out DIR --astc 6x6 --exe PROGRAM

Writes a copy of the folder, next to it or to --out, and leaves the original as it is. In the copy
each picture is a KTX2 file with mips and the models point at those. The program that loads them
needs the engine's `ktx2` and `zstd` features.

The engine's own asset processor does the work, through the example `compressed_image_saver`. Which
picture is a colour (sRGB) and which is data (linear) is read from the materials of the glTF, not
from file names. A picture that cannot be compressed safely is left as it was, and the end says why.
"""
import argparse
import base64
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import quote, unquote, unquote_to_bytes

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
COLOURS = {
    'baseColorTexture', 'emissiveTexture', 'sheenColorTexture', 'specularColorTexture',
    'diffuseTransmissionColorTexture', 'diffuseTexture', 'specularGlossinessTexture',
}
NORMALS = {'normalTexture', 'clearcoatNormalTexture'}
READS = {'PNG': 'png', 'JPEG': 'jpg', 'WEBP': 'webp'}
META = '''(
    meta_format_version: "1.0",
    asset: Process(
        processor: "LoadTransformAndSave<ImageLoader, IdentityAssetTransformer<Image>, CompressedImageSaver>",
        settings: (
            loader_settings: (format: FromExtension, is_srgb: %s, sampler: Default, asset_usage: ("RENDER_WORLD")),
            transformer_settings: (),
            saver_settings: (is_normal_map: %s, input_alpha_mode: Straight, output_alpha_mode: Straight),
        ),
    ),
)
'''


def roles(gltf):
    """What each image is used for, by its number: a set of 'colour', 'normal' and 'data'."""
    found = {}

    def look(thing):
        if isinstance(thing, list):
            for part in thing:
                look(part)
        elif isinstance(thing, dict):
            for key, value in thing.items():
                if key.endswith('Texture') and isinstance(value, dict) and 'index' in value:
                    texture = gltf['textures'][value['index']]
                    role = 'colour' if key in COLOURS else 'normal' if key in NORMALS else 'data'
                    if 'source' in texture:
                        found.setdefault(texture['source'], set()).add(role)
                look(value)

    look(gltf.get('materials', []))
    return found


def meta(uses):
    """The engine's settings for a picture with these uses, or None when no one setting is right."""
    if 'colour' in uses and len(uses) > 1:
        return None
    flag = {True: 'true', False: 'false'}
    return META % (flag['colour' in uses], flag[uses == {'normal'}])


def read_model(path):
    """The JSON of a model and, of a .glb, the bytes that travel with it."""
    raw = path.read_bytes()
    if path.suffix.lower() == '.gltf':
        return json.loads(raw), None
    magic, version, _ = struct.unpack_from('<4sII', raw)
    if magic != b'glTF' or version != 2:
        raise SystemExit(f'{path} is not a glTF 2 file')
    at, chunks = 12, {}
    while at + 8 <= len(raw):
        size, kind = struct.unpack_from('<I4s', raw, at)
        chunks[kind] = raw[at + 8:at + 8 + size]
        at += 8 + size
    return json.loads(chunks[b'JSON']), chunks.get(b'BIN\0', b'')


def view_bytes(gltf, view, binary):
    view = gltf['bufferViews'][view]
    first = view.get('byteOffset', 0)
    return binary[first:first + view['byteLength']]


def write_glb(path, gltf, binary, fresh):
    """Writes a .glb where some views, by number, hold other bytes than before."""
    out = bytearray()
    for number, view in enumerate(gltf.get('bufferViews', [])):
        if 'uri' in gltf['buffers'][view.get('buffer', 0)]:
            continue  # This slice belongs to a different file.
        if view.get('buffer', 0) != 0 or 'extensions' in view:
            raise SystemExit(f'{path.name}: its data lies in several buffers or is packed (meshopt). Pack its textures first.')
        part = fresh.get(number)
        part = view_bytes(gltf, number, binary) if part is None else part
        out += bytes(-len(out) % 16)
        view['byteOffset'], view['byteLength'] = len(out), len(part)
        out += part
    out += bytes(-len(out) % 4)
    if gltf.get('buffers'):
        gltf['buffers'][0]['byteLength'] = len(out)
    write_glb_chunks(path, gltf, struct.pack('<I4s', len(out), b'BIN\0') + out)


def write_glb_chunks(path, gltf, tail):
    text = json.dumps(gltf, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    with path.open('wb') as file:
        file.write(struct.pack('<4sIII4s', b'glTF', 2, 20 + len(text) + len(tail), len(text), b'JSON'))
        file.write(text)
        file.write(tail)


def update_glb_uris(path, gltf):
    """External images changed. Keep the geometry and all other chunks byte for byte."""
    with path.open('rb') as file:
        file.seek(12)
        length, kind = struct.unpack('<I4s', file.read(8))
        if kind != b'JSON':
            raise SystemExit(f'{path.name}: expected a JSON chunk first')
        file.seek(length, os.SEEK_CUR)
        tail = file.read()
    write_glb_chunks(path, gltf, tail)


def image_buffer(gltf, image):
    view = gltf['bufferViews'][image['bufferView']]
    return gltf['buffers'][view.get('buffer', 0)]


def image_bytes(gltf, image, folder, binary):
    if 'bufferView' in image:
        buffer = image_buffer(gltf, image)
        if 'uri' in buffer:
            uri = buffer['uri']
            if not uri.startswith('data:'):
                view = gltf['bufferViews'][image['bufferView']]
                with (folder / unquote(uri)).open('rb') as file:
                    file.seek(view.get('byteOffset', 0))
                    return file.read(view['byteLength'])
            binary = image_bytes(gltf, buffer, folder, None)
        return view_bytes(gltf, image['bufferView'], binary)
    uri = image['uri']
    if uri.startswith('data:'):
        head, body = uri.split(',', 1)
        return base64.b64decode(body) if head.endswith(';base64') else unquote_to_bytes(body)
    return (folder / unquote(uri)).read_bytes()


def gpu_bytes(ktx2):
    """What a KTX2 file takes in graphics memory, all mips together."""
    if ktx2[:7] != b'\xabKTX 20':
        raise SystemExit('the engine did not write a KTX2 file')
    levels = max(struct.unpack_from('<I', ktx2, 40)[0], 1)
    return sum(struct.unpack_from('<Q', ktx2, 80 + 24 * level + 16)[0] for level in range(levels))


def plain_bytes(width, height, mips):
    """What a picture takes when it is not compressed: four bytes a dot."""
    total = width * height * 4
    while mips and (width > 1 or height > 1):
        width, height = max(width // 2, 1), max(height // 2, 1)
        total += width * height * 4
    return total


def engine(before, after, astc, exe):
    """Runs the engine's asset processor over a folder of pictures and their .meta files."""
    env = {**os.environ}
    env.pop('BEVY_COMPRESSED_IMAGE_SAVER_ASTC', None)
    if astc:
        env['BEVY_COMPRESSED_IMAGE_SAVER_ASTC'] = astc
    features = 'ocak_phone,png,webp,asset_processor,compressed_image_saver'
    # The shared example also has a windowed mode. Winit needs a backend at compile time.
    if sys.platform.startswith('linux'):
        features += ',x11'
    program = [str(exe)] if exe else [
        'cargo', 'run', '--release', '--example', 'compressed_image_saver', '--no-default-features',
        '--features', features, '--']
    done = subprocess.run([*program, '--pack', str(before), str(after)], cwd=ROOT, env=env)
    if done.returncode:
        raise SystemExit('the engine could not compress the pictures')


def pack(folder, out, astc=None, exe=None, run=engine):
    """Packs a folder of models. Returns bytes: on disk old and new, on the chip old, old with mips and new."""
    folder = folder.resolve()
    models = sorted(path for path in folder.rglob('*') if path.suffix.lower() in ('.gltf', '.glb'))
    if not models:
        raise SystemExit(f'{folder} holds no .gltf or .glb file')
    if out.exists():
        raise SystemExit(f'{out} is there already')
    block = [int(side) for side in (astc or '4x4').split('x')]
    # Several models may share a picture, so a picture on disk is known by its path.
    jobs, opened, whys, keep = {}, [], {}, set()
    for number, path in enumerate(models):
        gltf, binary = read_model(path)
        opened.append((path, gltf, binary))
        used = roles(gltf)
        # Another model may still name the original even though no material uses its image.
        for image, source in enumerate(gltf.get('images', [])):
            uri = source.get('uri', 'data:')
            if image not in used and not uri.startswith('data:'):
                keep.add((path.parent / unquote(uri)).resolve())
        for image, uses in used.items():
            source = gltf['images'][image]
            uri = source.get('uri', 'data:')
            embedded = 'bufferView' in source and 'uri' not in image_buffer(gltf, source)
            if embedded:
                # A GLB view has only one copy of the pixels, even if several images name it.
                key = (number, 'view', source['bufferView'])
            elif uri.startswith('data:'):
                key = (number, image)
            else:
                key = (path.parent / unquote(uri)).resolve()
            job = jobs.setdefault(key, {'uses': set(), 'places': [], 'embedded': embedded})
            job['uses'] |= uses
            job['places'].append((number, image))
    disk_old = disk_new = chip_old = chip_mips = chip_new = 0
    with tempfile.TemporaryDirectory() as work:
        before, after = Path(work) / 'before', Path(work) / 'after'
        before.mkdir()
        taken = set()
        for name, (key, job) in enumerate(jobs.items()):
            number, image = job['places'][0]
            path, gltf, binary = opened[number]
            source = gltf['images'][image]
            shown = key.name if isinstance(key, Path) else f'{path.name} image {image}'
            if isinstance(key, Path):
                if not key.is_relative_to(folder):
                    whys[shown] = 'lies outside the folder'
                    continue
                dest = key.with_suffix('.ktx2')
            elif job['embedded']:
                dest = None
            else:
                dest = path.with_name(f'{path.stem}_{image}.ktx2')
            data = image_bytes(gltf, source, path.parent, binary)
            if data[:7] == b'\xabKTX 20':
                continue
            with Image.open(io.BytesIO(data)) as picture:
                kind, size = picture.format, picture.size
            settings = meta(job['uses'])
            if dest is not None and (dest in taken or dest.exists()):
                whys[shown] = f'would overwrite {dest.name}'
            elif settings is None:
                whys[shown] = 'is used as a colour and as data'
            elif kind not in READS:
                whys[shown] = f'is a {kind} file'
            elif size[0] % block[0] or size[1] % block[1]:
                whys[shown] = f'is {size[0]}x{size[1]}, not whole blocks of {block[0]}x{block[1]}'
            else:
                if dest is not None:
                    taken.add(dest)
                job['dest'], job['old_size'] = dest, len(data)
                job['file'], job['size'] = f'{name}.{READS[kind]}', size
                (before / job['file']).write_bytes(data)
                (before / f'{job["file"]}.meta').write_text(settings, encoding='utf-8')
        todo = [job for job in jobs.values() if 'file' in job]
        if not todo:
            raise SystemExit('no picture to compress' + ''.join(f'\n{shown} {why}' for shown, why in whys.items()))
        run(before, after, astc, exe)
        for job in todo:
            path = after / job['file']
            if not path.exists():
                raise SystemExit(f'the engine did not write {path.name}, see its messages above')
            job['fresh'] = path.read_bytes()
            disk_old += job['old_size']
            disk_new += len(job['fresh'])
            chip_old += plain_bytes(*job['size'], mips=False)
            chip_mips += plain_bytes(*job['size'], mips=True)
            chip_new += gpu_bytes(job['fresh'])

    shutil.copytree(folder, out)
    fresh = [{} for _ in models]
    for key, job in jobs.items():
        if 'fresh' in job:
            for number, image in job['places']:
                fresh[number][image] = job
            if job['dest'] is not None:
                (out / job['dest'].relative_to(folder)).write_bytes(job['fresh'])
            if isinstance(key, Path) and key not in keep:
                (out / key.relative_to(folder)).unlink()
    for (path, gltf, binary), images in zip(opened, fresh):
        here, views = out / path.relative_to(folder), {}
        for image, job in images.items():
            source = gltf['images'][image]
            if job['dest'] is None:
                views[source['bufferView']] = job['fresh']
                continue
            uri = quote(Path(os.path.relpath(job['dest'], path.parent)).as_posix())
            gltf['images'][image] = {**{key: value for key, value in source.items() if key not in ('bufferView', 'mimeType')}, 'uri': uri}
        if binary is None:
            here.write_text(json.dumps(gltf, indent=2), encoding='utf-8')
        elif views:
            for source in gltf['images']:
                if source.get('bufferView') in views:
                    source['mimeType'] = 'image/ktx2'
            write_glb(here, gltf, binary, views)
        elif images:
            update_glb_uris(here, gltf)
    for shown, why in whys.items():
        print(f'left as it was: {shown} {why}')
    return {'pictures': len(todo), 'disk_old': disk_old, 'disk_new': disk_new, 'chip_old': chip_old, 'chip_mips': chip_mips, 'chip_new': chip_new}


def main(words=None):
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument('folder', type=Path)
    ask.add_argument('--for', dest='device', choices=('pc', 'phone'), default='pc')
    ask.add_argument('--astc', default='4x4', help='block of ASTC, 4x4 is the finest and 8x8 a quarter of its bytes')
    ask.add_argument('--out', type=Path)
    ask.add_argument('--exe', type=Path, help='a built compressed_image_saver example, instead of cargo run')
    asked = ask.parse_args(words)
    folder = asked.folder if asked.folder.is_dir() else ROOT / asked.folder
    if not folder.is_dir():
        raise SystemExit(f'{asked.folder} is not a folder')
    phone = asked.device == 'phone'
    out = asked.out or folder.with_name(f'{folder.name}-{"astc" if phone else "bc"}')
    got = pack(folder, out, asked.astc if phone else None, asked.exe and asked.exe.resolve())

    def fell(old, new):
        return f'{old:,} -> {new:,} bytes ({(new / old - 1) * 100:+.1f}%)'

    print(f'{got["pictures"]} pictures, {"ASTC " + asked.astc if phone else "BC"}, in {out}')
    print(f'on disk:                 {fell(got["disk_old"], got["disk_new"])}')
    print(f'on the chip, with mips:  {fell(got["chip_mips"], got["chip_new"])}')
    print(f'the old files as the engine loads them, without mips: {got["chip_old"]:,} bytes')


if __name__ == '__main__':
    sys.exit(main())
