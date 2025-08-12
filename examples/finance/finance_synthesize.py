import os
from pathlib import Path

import pydrantic
from pydrantic.variables import FormatStringVariable

from cartridges.data.chunkers import TokenChunker
from cartridges.synthesize import SynthesizeConfig
from cartridges.synthesizers.self_study import SelfStudySynthesizer
from cartridges.utils import WandBConfig
from cartridges.data.resources import  FileTextResource
from cartridges.clients.tokasaurus import TokasaurusClient

LOCAL_PATH = "/Users/mauri/.cache/huggingface/datasets/PatronusAI___financebench/default/0.0.0/e04404e3a97f69f79c14d42f24981a1c9c3bcd18/AMD_2022_10K.md"

client = TokasaurusClient.Config(
    url="https://whymauri--toka-llama-3-2-3b-1xa10-batch-serve.modal.run",
    model_name="meta-llama/Llama-3.2-3B-Instruct",
)

config = SynthesizeConfig(

    synthesizer=SelfStudySynthesizer.Config(
        client=client,
        max_rounds=1,
        prob_thinking=0.2,
        tools=[],
        resources=[
             FileTextResource.Config(
                path=LOCAL_PATH,
                seed_prompts=[
                    "structuring",
                    "summarization",
                    "question",
                    "use_case",
                    "creative",
                ],
                chunker=TokenChunker.Config(
                    tokenizer=client.model_name,
                    min_tokens_per_chunk=512,
                    max_tokens_per_chunk=1024,
                ),
            )
        ],
    ),

    num_samples=8192, 
    batch_size=32,  
    max_num_batches_in_parallel=256,

    name=FormatStringVariable(f"{Path(__file__).stem}_{{synthesizer.client.model_name}}_n{{num_samples}}"),
    run_id=FormatStringVariable("{name}"),
    output_dir=os.environ.get("CARTRIDGES_OUTPUT_DIR", "."),
    wandb=WandBConfig(
        project="cartridges", 
        entity="mau",
        tags=[f"test_finance_synthesis"],
    ),
    save_wandb_artifact=False,
    save_wandb_preview=False,
)


if __name__ == "__main__": 

    pydrantic.main([config])