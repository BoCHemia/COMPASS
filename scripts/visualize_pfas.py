# This script was used to explore PFAS, I left the script here for the record.
# Data / methods might be outdated.
from config.datasets import DATASETS
from modules.modeling import *
from modules.visualizing import *

###### Plot 1: enviPath PFAS on NIST PFAS #####

# load reference coordinates
reference_folder = 'PFAS'
reference_file = DATASETS["PFAS"]
reference_coordinates = load_coordinates(reference_folder, reference_file)

# load input coordinates, to be mapped to reference
input_folder = 'input'
input_file = 'enviPath'
reference_file = DATASETS["PFAS"]
new_coordinates = load_coordinates(folder_name=input_folder, file_name=input_file, reference_data=reference_file)

figure = chemical_space_plot_grey(reference_coordinates, hover_data=['INCHIKEY', 'SMILES'], opacity=0.8)
figure = map_input_data(figure, new_coordinates, nametag=input_file,
                        hover_name='PREFERRED_NAME', hover_data=['INCHIKEY', 'SMILES'], opacity=1)
figure = map_input_data(figure, new_coordinates, nametag=input_file,
                        hover_name='PREFERRED_NAME', hover_data=['INCHIKEY', 'SMILES'],
                        # column_for_color_map='SIZE', color_type='continuous', palette='Bluered',
                        color="red",  opacity=1)
figure.show()

# Save figure
output_filename = f'{reference_file}_{input_file}'
save_figure(figure, output_filename)

##### Plot 2: NIST PFAS on ZeroPM ######
reference_folder = 'ZeroPM'
reference_file = DATASETS["ZeroPM"]
reference_coordinates = load_coordinates(reference_folder, reference_file)

# load input coordinates, to be mapped to reference
input_folder = 'input'
input_file_2 = 'pfas_market_inventory'
new_coordinates_2 = load_coordinates(folder_name=input_folder, file_name=input_file_2, reference_data=reference_file)


figure = chemical_space_plot_grey(reference_coordinates, hover_data=['INCHIKEY', 'SMILES'], opacity=0.5)
figure = map_input_data(figure, new_coordinates_2, nametag=input_file_2,
                        hover_name='PREFERRED_NAME', hover_data=['INCHIKEY', 'CAS', 'Synonyms'])
figure.show()
output_filename = f'{reference_file}_{input_file_2}'
save_figure(figure, output_filename)
