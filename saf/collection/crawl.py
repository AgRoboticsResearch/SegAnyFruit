"""Collect fruit images from the merged WebFruits or WebOOD query vocabulary."""
import argparse
from pathlib import Path
from saf.common import ROOT, read_json, write_json

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vocabulary', choices=['webfruits', 'webood'], default='webfruits')
    parser.add_argument('--fruit', nargs='+', help='Vocabulary keys, e.g. apple mango; omitted means all.')
    parser.add_argument('--sources', nargs='+', choices=['search', 'flickr', 'gbif', 'inat'], default=['search'])
    parser.add_argument('--output', type=Path, default=Path('data/collected'))
    parser.add_argument('--max-images', type=int, default=500)
    parser.add_argument('--list', action='store_true', help='List available fruit keys without requests.')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    vocabulary = read_json(ROOT / f'configs/fruits/{args.vocabulary}.json')
    if args.list:
        for key, record in vocabulary.items():
            print(f'{key:24s} {record["display_name"]}')
        return
    fruits = args.fruit or list(vocabulary)
    unknown = set(fruits) - vocabulary.keys()
    if unknown:
        parser.error(f'Unknown fruit keys: {sorted(unknown)}')
    if args.max_images < 1:
        parser.error('--max-images must be positive')
    jobs = [(key, source) for key in fruits for source in args.sources]
    print(f'{len(fruits)} fruits; {len(jobs)} source jobs; output: {args.output}')
    if args.dry_run:
        return
    write_json(args.output / 'collection_plan.json', dict(vocabulary=args.vocabulary, fruits=fruits,
        sources=args.sources, max_images_per_source=args.max_images))
    for key, source in jobs:
        cfg = vocabulary[key]
        dest = str(args.output / key / source)
        if source == 'search':
            from saf.collection.sources.search import run_crawl
            run_crawl(output_dir=dest, max_num=args.max_images, category_filter=None,
                      keywords_config=cfg['search_keywords'])
        elif source == 'flickr':
            from saf.collection.sources.flickr import collect
            collect(cfg['flickr_keywords'], Path(dest), args.max_images)
        elif source == 'gbif':
            from saf.collection.sources.gbif import run
            run(argparse.Namespace(taxon_key=None, taxon_name=cfg['gbif_taxon_name'],
                output_dir=dest, max_num=args.max_images, country=None, exclude_inat=False,
                download=False, check_download=None))
        else:
            from saf.collection.sources.inaturalist import run_crawl
            run_crawl(taxon_id=None, taxon_name=cfg['inat_taxon_name'], output_dir=dest,
                max_num=args.max_images, daily_limit=9000, open_license_only=True,
                place_id=None, d1=None, d2=None)

if __name__ == '__main__':
    main()
