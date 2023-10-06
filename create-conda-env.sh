export python_version="3.10"
export name="mt_ubarn"
if ! [ -z "$1" ]
then
    export name=$1
fi


export target=/home/dumeuri/virtualenv/$name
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

# End
#Install torchmuntan be sure that it is downlaoded beforehand

# shellcheck disable=SC2164
cd ../torchmuntan
pip install -e .
# shellcheck disable=SC2164
cd ../multitask_ubarn
pip install -e .
conda deactivate
