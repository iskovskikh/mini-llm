import sys
from pathlib import Path
import click

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tokenizer.tokenizer import BytePairEncodingTokenizer


@click.command()
@click.argument("dataset", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--vocab-size",
    type=click.IntRange(min=260),
    default=32_000,
    show_default=True,
    help="Target vocabulary size.",
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("tokenizer.json"),
    show_default=True,
    help="Path to save tokenizer model.",
)
def main(dataset: Path, vocab_size: int, output: Path) -> None:
    text = dataset.read_text(encoding="utf-8")

    tokenizer = BytePairEncodingTokenizer()
    tokenizer.train(text, vocab_size=vocab_size)
    tokenizer.build_mappings()

    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output)
    click.echo(f"Tokenizer saved to: {output}")


if __name__ == "__main__":
    main()
