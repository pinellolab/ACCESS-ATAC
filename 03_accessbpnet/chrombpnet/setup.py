from setuptools import setup,find_packages


from pathlib import Path

requirements = Path(__file__).with_name("requirements.txt")
install_requires = [
    line.strip() for line in requirements.read_text().splitlines()
    if line.strip() and not line.lstrip().startswith("#")
]

config = {
    'name': 'chrombpnet',
    'author_email': 'anusri @ stanford.edu',
    'license': 'MIT',
    'include_package_data': True,
    'description': 'chrombpnet predicts chromatin accessibility from sequence',
    'download_url': 'https://github.com/kundajelab/chrombpnet',
    'version': '0.1.6',
    'packages': find_packages(),
    'python_requires': '>=3.8',
    'install_requires': install_requires,
    'zip_safe': False,
    'scripts':[
               'chrombpnet/training/models/bpnet_model.py',
               'chrombpnet/training/models/chrombpnet_with_bias_model.py'
    ],
    'entry_points': {'console_scripts': [
        'chrombpnet = chrombpnet.CHROMBPNET:main',
        'print_meme_motif_file = chrombpnet.data.__init__:print_meme_motif_file']}
}

if __name__== '__main__':
    setup(**config)
