import os
import SimulationASC  # pylint: disable=unused-import

# Read resources.

_PACKAGE_PATH = os.path.dirname(SimulationASC.__file__)

noise_files = [
    'noise_inputs/ITM_O3.csv', 'noise_inputs/ETM_O3.csv',
    'noise_inputs/n_osem_L.txt', 'noise_inputs/n_osem_P.txt',
    'noise_inputs/O3_power_psd.csv'
]
transfer_files = [
    'transfer_functions/tf_topL_2_tstP.txt',
    'transfer_functions/tf_topL_2_tstP.txt',
    'transfer_functions/tf_topNL_2_tstP.txt',
    'transfer_functions/tf_topNP_2_tstP.txt'
]
reference_data_file = 'noise_inputs/aicReferenceData_Aplus.txt'
noise_files = [
    os.path.join(_PACKAGE_PATH, f)
    for f in noise_files
]
transfer_files = [
    os.path.join(_PACKAGE_PATH, f)
    for f in transfer_files
]

reference_data_file = os.path.join(_PACKAGE_PATH, reference_data_file)
