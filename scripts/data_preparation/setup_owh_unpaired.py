"""Link the ACCV2020 OverwaterHaze unpaired hazy/clean pools into BasicSR."""

import argparse
from pathlib import Path


IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}


def list_images(folder):
    return sorted(path for path in folder.iterdir()
                  if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and not path.name.startswith('.'))


def link_directory(source, destination):
    if destination.is_symlink():
        if destination.resolve() == source:
            return
        raise FileExistsError(f'{destination} points to {destination.resolve()}, expected {source}.')
    if destination.exists():
        raise FileExistsError(f'Refusing to replace non-symlink directory: {destination}.')
    destination.symlink_to(source, target_is_directory=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src', type=Path, default=Path('/home/yxy/xyy/datasets/OverwaterHaze-ACCV2020'))
    parser.add_argument('--out', type=Path, default=Path('datasets/OWH/Unpaired'))
    args = parser.parse_args()

    source_root = args.src.expanduser().resolve()
    output_root = args.out.expanduser().resolve()
    pools = {}
    for category, source_name in (('hazy', 'hazy'), ('clean', 'clean')):
        source = source_root / 'train' / source_name
        images = list_images(source)
        if not images:
            raise RuntimeError(f'No images found in {source}.')
        pools[category] = (source, images)

    train_root = output_root / 'train'
    train_root.mkdir(parents=True, exist_ok=True)
    for category, (source, images) in pools.items():
        destination = train_root / category
        link_directory(source, destination)
        linked_images = list_images(destination)
        assert len(linked_images) == len(images)
        print(f'{destination}: {len(images)} images -> {source}')

    print('The two pools are independent; do not pair images by filename.')


if __name__ == '__main__':
    main()
