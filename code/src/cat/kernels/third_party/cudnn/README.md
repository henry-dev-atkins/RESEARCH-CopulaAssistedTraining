[Experiment code](../../../../../README.md) / [Reproduction guide](../../../../../reproduction.md) / cuDNN headers

# Local cuDNN headers

The native [CUDA implementation](../../cuda/exact_acquisition.cu) includes `cudnn.h` and `cudnn_graph.h`. The [build script](../../build.py) searches the `include/` directory next to this file. The CPU walkthrough and nanochat do not use this directory.

For the Windows CUDA 12 setup, [VERSION.txt](VERSION.txt) records the NVIDIA cuDNN 9.10.2.21 archive URL and its SHA-256 digest. The [SDK licence](LICENSE) is included for reference. Obtain the files directly from NVIDIA under the applicable terms.

After extracting the matching archive, open PowerShell in `code/`. Set `$source` to the extracted include directory. This copies the seven headers used in the original build.

```powershell
$source = Read-Host 'Path to the extracted cuDNN include directory'
$destination = 'src/cat/kernels/third_party/cudnn/include'
$headers = @('cudnn.h', 'cudnn_adv.h', 'cudnn_backend.h', 'cudnn_cnn.h',
             'cudnn_graph.h', 'cudnn_ops.h', 'cudnn_version.h')
New-Item -ItemType Directory -Force -Path $destination | Out-Null
foreach ($header in $headers) {
    Copy-Item -LiteralPath (Join-Path $source $header) -Destination $destination -ErrorAction Stop
}
```

Keep these headers local. The include directory is ignored by Git. The build tracks file contents, so keep the same version when comparing runs.
