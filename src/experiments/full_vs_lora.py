import csv
from unittest.mock import patch
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.utils import importer
from statistics import mean, stdev
from lora_parameters import find_best_lora_config

def main():
    args, parser = importer.parse_args_experiment()
    lora = importer._import_lora()
    bert = importer._import_bert()

    seeds = [42, 43, 44]
    noise_levels = ["Worst", "Med", "Best"]
    sample_size = "0000"


    #noisy_val_acc =[]
   # clean_val_acc = []

    best_config = find_best_lora_config(lora,  args.train_data_prefix+"Med.csv",
                                        args.val_data_prefix+"Med.csv",
                                        args.test_data_path)

    print("Best lora config is: ", best_config)

    path = Path("results/full_vs_lora_table.csv")
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # First header row
        writer.writerow([
            "Noise level",
            "",
            "Full tuning:", "",
            "LoRA:",
            "",
            "Full tuning minus LoRA"
        ])

        writer.writerow([
            "", "mean","stddev","mean","stddev", "mean","stddev"
        ])

    for noise in noise_levels:
        lora_test_acc = []
        bert_test_acc = []
        bert_minus_lora = []

        for seed in seeds:
            cli_args = ["NOISE-lora.py",
                       "--seed", str(seed),
                        "--rank", str(best_config["rank"]),
                        "--lora-alpha", str(best_config["alpha"]),
                        "--lora-dropout", str(best_config["dropout"]),
                        "--train-data-path", args.train_data_prefix+noise+ ".csv",
                        "--val-data-path", args.val_data_prefix+noise+ ".csv",
                        "--test-data-path", args.test_data_path

                        #"--train-data-path", "../../data/samples4" + sample_size + "train" + noise + ".csv",
                        #"--val-data-path", "../../data/samples1" + sample_size + "val" + noise + ".csv",
                        #"--test-data-path", "../../data/samplesTest.csv"
                       ]
            with patch.object(sys, "argv", cli_args):
                print(
                    f"\n--- Experiment: Seed {seed}, Lora: ---"
                )
                # Train with lora
                history_lora = lora.run_or_load_experiment()

            cli_args = ["NOISE-bert.py",
                        "--seed", str(seed),
                        "--train-data-path", args.train_data_prefix+noise+ ".csv",
                        "--val-data-path", args.val_data_prefix+noise+ ".csv",
                        "--test-data-path", args.test_data_path

                        #"--train-data-path", "../../data/samples4" + sample_size + "train" + noise + ".csv",
                        #"--val-data-path", "../../data/samples1" + sample_size + "val" + noise+ ".csv",
                        #"--test-data-path", "../../data/samplesTest.csv"
                        ]
            with patch.object(sys, "argv", cli_args):
                print(
                    f"\n--- Experiment: Seed {seed}, Whole training: ---"
                )
                #Train  full bert
                history_bert = bert.whole_training()

            #Extract test accuracy
            lora_test_acc.append( history_lora["test_accuracy"])
            bert_test_acc.append ( history_bert["test_accuracy"])
            bert_minus_lora.append (history_bert["test_accuracy"] - history_lora["test_accuracy"])
            #noisy_val_acc.append (history_lora_noisy["val_accuracy"][-1])
            #clean_val_acc.append(history_lora_clean["val_accuracy"][-1])

        #mean and stddev between different seeds and for one noise level
        mean_lora_test_acc = mean(lora_test_acc)
        mean_bert_test_acc = mean(bert_test_acc)
        mean_bert_minus_lora= mean(bert_minus_lora)
       # mean_noisy_val_acc = mean(noisy_val_acc)
      #  mean_clean_val_acc = mean(clean_val_acc)
        standdev_l = stdev(lora_test_acc)
        standdev_b = stdev(bert_test_acc)
        standdev_bert_minus_lora=stdev(bert_minus_lora)
       # standdev_nv = stdev(noisy_val_acc)
      #  standdev_cv = stdev(clean_val_acc)


        with open(path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)#, fieldnames=fieldnames)
            writer.writerow([ noise, mean_bert_test_acc, standdev_b, mean_lora_test_acc, standdev_l,
                              mean_bert_minus_lora, standdev_bert_minus_lora
                              ])

    print(f"Results successfully saved to CSV: full_vs_lora_table.csv")


if __name__ == "__main__":
    main()
