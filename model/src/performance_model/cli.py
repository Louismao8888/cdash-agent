import argparse,json
from pathlib import Path
import pandas as pd
from .pelt import PeltConfig
from .events import flag_series

def main():
    parser=argparse.ArgumentParser(description='Flag offline PELT candidates from a normalized runtime CSV')
    parser.add_argument('--input',required=True)
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--direction',choices=['both','slower'],default='both')
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args()
    output=Path(args.output)
    if output.resolve() in (Path(args.input).resolve(),Path(args.config).resolve()):
        parser.error('Output must not replace input observations or configuration')
    if output.exists() and not args.overwrite:parser.error('Output exists; choose another path or explicitly use --overwrite')
    config=PeltConfig(**json.loads(Path(args.config).read_text()))
    data=pd.read_csv(args.input,float_precision="round_trip");events=[]
    required={'series_id','case','timer','date','value'}
    if not required<=set(data):parser.error(f'Missing input fields: {required-set(data)}')
    if data[list(required)].isna().any().any():parser.error('Missing required input values')
    # Do not concatenate independent series into a single detector stream.
    for key,g in data.groupby('series_id',sort=False,dropna=False):
        events.extend(flag_series(g,config))
    if args.direction=='slower':events=[e for e in events if e['direction']=='slower']
    text=''.join(json.dumps(e,allow_nan=False)+'\n' for e in events)
    output.write_text(text)
    print(f'{len(events)} candidate events written to {output}')
if __name__=='__main__':main()
