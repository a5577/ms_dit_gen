# STL-10 data

The large prepared arrays are intentionally excluded from the Git repository.

Place the original STL-10 binary files in `data/stl10_binary/`:

- `train_X.bin`
- `train_y.bin`
- `test_X.bin`
- `test_y.bin`

Official source: <https://cs.stanford.edu/~acoates/stl10/stl10_binary.tar.gz>

The data loader can resize the images to 64×64 and create the 10,000/3,000
stratified split directly from these files. A prepared cache named
`data/stl10_64x64.npz` is also supported when generated locally.
