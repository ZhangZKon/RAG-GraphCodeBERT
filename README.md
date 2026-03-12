## Dependency

- torch >=1.9.0
- transformers >=4.16.2

## Project Structure

Structure of the project

> |--Data
>
> ​	|--type2label_all.json (the mapping relationship between label id (numeric) and bugtype (string) )
>
> ​	|--type_map.md
>
> ​	|--train/val/test_data.csv (data used for experiment)
>
> |--Models
>
> ​	|--CompDefect ( the model )
> ​	|--Asym-RAG (the model used for ablation study)
>
> |--parser (tools used for extract data-flow，https://github.com/tree-sitter)
>
> |--utils
>
	

## CompDefect replication

```
cd Models/CompDefect
```

#### Training

To train the CompDefect model, you can use the command like this:

```
bash train_all.sh
```

#### Evaluating

To evaluate the model with test data, you can use the command like this:

```
bash eval_all.sh
```
