from __future__ import annotations

import argparse
import json

from datasets.head_tartan_transfer import prepare_transfer_cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviewed-data", required=True)
    parser.add_argument("--args", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = prepare_transfer_cache(args.reviewed_data, args.args, args.output)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
