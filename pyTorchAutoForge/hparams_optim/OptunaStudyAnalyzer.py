'''
Script created by PeterC, 12-07-2024, to analyze statistics and performance of Optuna studies
'''
import optuna, os

def GetOptunaStudy(studyName:str, storagePath:str='optuna_db') -> optuna.study.Study:
    """Load an Optuna study from the SQLite file ``<storagePath>/<studyName>.db``.

    Raises:
        FileNotFoundError: If the database file does not exist.
    """
    # Check the database file, then build the URL that Optuna expects
    databasePath = os.path.join(storagePath, studyName + '.db')
    if not os.path.exists(databasePath):
        raise FileNotFoundError(f'Optuna database not found at: {databasePath}')

    storageUrl = f'sqlite:///{databasePath}'
    print('Loading study from storage path: ', storageUrl)

    # Load study
    studyObj = optuna.load_study(study_name=studyName, storage=storageUrl)

    return studyObj

def VisualizeStudy_OptimHistory(studyObj:optuna.study.Study) -> None:
    fig = optuna.visualization.plot_optimization_history(studyObj)
    fig.show()

def VisualizeStudy_HyperparamsImportance(studyObj: optuna.study.Study) -> None:
    fig = optuna.visualization.plot_param_importances(studyObj)
    fig.show()

def VisualizeStudy_Timeline(studyObj: optuna.study.Study) -> None:
    fig = optuna.visualization.plot_timeline(studyObj)
    fig.show()

# %% TEST SCRIPT
def main():
    print('\n\n----------------------------------- TEST SCRIPT: AnalyzeOptunaStudy.py -----------------------------------\n')
    # Get study object
    studyName = 'HorizonExtractionEnhancer_deepNNv8_funny-ram-724'
    storagePath = 'optuna_db'
    studyObj = GetOptunaStudy(studyName)

if __name__ == '__main__':
    main()