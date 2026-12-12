import argparse
from pathlib import Path
from gamehit.predictor import Predictor
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description='GameHit AI V63 — batch inference')
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', default=Path('submission.csv'), type=Path)
    parser.add_argument('--template', type=Path)
    args = parser.parse_args()
    result = Predictor().predict(pd.read_csv(args.input, dtype={'id': str}))
    if args.template:
        template = pd.read_csv(args.template, dtype={'id': str})
        if not template.id.is_unique or set(template.id) != set(result.id):
            raise ValueError('IDs differ from submission template.')
        result = template[['id']].merge(result, on='id', validate='one_to_one')
    result.to_csv(args.output, index=False, float_format='%.10f')
    print(f'Saved {len(result)} V63 predictions to {args.output}')

if __name__ == '__main__':
    main()
