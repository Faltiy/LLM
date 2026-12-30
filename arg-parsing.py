"""Try out argparse: read the batch size from the command line and print it.

Run: python arg-parsing.py -batch_size 32
"""
import argparse

parser = argparse.ArgumentParser(description='Print the batch size given on the command line.')

# The value is stored under the flag's name, so -batch_size becomes args.batch_size.
parser.add_argument('-batch_size', type=int, required=True, help='Please provide a batch_size')

args = parser.parse_args()
batch_size = args.batch_size

print(f'batch size: {batch_size}')
