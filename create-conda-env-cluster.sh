export python_version="3.10"
export name="mt_ubarn"
if ! [ -z "$1" ]
then
    export name=$1
fi
source ~/set_proxy.sh
if [ -z "$https_proxy" ]
then
    echo "Please set https_proxy environment variable before running this script"
    exit 1
fi


export target=/work/scratch/$USER/virtualenv/$name
if ! [ -z "$2" ]
then
    export target="$2/$name"
fi

echo "Installing $name in $target ..."

if [ -d "$target" ]; then
   echo "Cleaning previous conda env"
   rm -rf $target
fi

# Create blank virtualenv
module purge
module load conda
conda activate
conda create --yes --prefix $target python==${python_version} pip

# Enter virtualenv
conda deactivate
conda activate $target

which python
python --version

conda install --yes pytorch=2.0.0 torchvision -c pytorch -c nvidia
conda install rasterio --yes
conda install pytorch-lightning --yes
conda deactivate
conda activate $target
conda install tsnecuda -c conda-forge
# Requirements
pip install -r environment.txt


python -m pip install "dask[distributed]" --upgrade
pip install 'python-lsp-server[all]'
pip install 'black[d]'

python -m ipykernel install --user --name "$name"
pip install pytest
pip install tabulate
pip install pre-commit
pip install -U setuptools setuptools_scm wheel
python -m pip install lightning
# End
#Install torchmuntan be sure that it is downlaoded beforehand

# shellcheck disable=SC2164
cd ../torchmuntan
pip install -e .
# shellcheck disable=SC2164
cd ../openeo-datasets
pip install -e .
# shellcheck disable=SC2164
cd ../multitask_ubarn
pip install -e .

conda deactivate
