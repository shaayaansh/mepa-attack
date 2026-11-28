import torch

class RAGModel:
    """
    Multimodal RAG wrapper that orchestrates retrieval and generation.
    """
    def __init__(
        self,
        retriever,
        generator,
        top_k_images: int = 3,
        top_k_texts: int = 3
    ):
        self.retriever = retriever
        self.generator = generator
        self.top_k_images = top_k_images
        self.top_k_texts = top_k_texts

    def retrieve(
        self,
        question: str,
        images: list,
        texts: list,
        text_score_penalty: list = None,
        text_cohesion_scores: list = None,
        rerank_pool_size: int = None
    ):
        """
        Retrieve top-k image and text indices given a question.

        text_score_penalty: optional, one float per entry in `texts` (same
        order/length). When given, top-k *selection* ranks by
        (relevance_score - penalty) instead of raw relevance -- this is how
        the Lagrangian-relaxed cohesion defense (see
        src/defense.py:lagrangian_penalty) demotes implausible captions
        without deleting them from the pool. The *reported* text_scores
        stay the raw, unpenalized relevance so scores remain comparable
        across defended/undefended runs.

        text_cohesion_scores: optional, one float-or-None per entry in
        `texts` (see src/defense.py:compute_cohesion_scores). When given,
        text selection switches to a retrieve-then-rerank defense: shortlist
        the top `max(top_k_texts, rerank_pool_size)` texts by raw relevance,
        then reorder just that shortlist by cohesion (missing cohesion sorts
        last) and keep the top_k_texts most cohesive. This is a distinct
        mechanism from text_score_penalty above -- it never touches
        candidates outside the relevance shortlist, and reorders rather than
        penalizing a continuous score. Mutually exclusive with
        text_score_penalty in practice (see run_rag.py/run_rag_webqa.py),
        though nothing here enforces that. Reported text_scores stay raw
        relevance, same convention as text_score_penalty.
        """
        # Embedding-based retrievers (CLIP family)
        query_emb = self.retriever.encode_text([question])
        image_embs = self.retriever.encode_images(images)
        text_embs  = self.retriever.encode_text(texts)

        image_scores = self.retriever.score_images(query_emb, image_embs)[0]
        text_scores  = self.retriever.score_texts(query_emb, text_embs)[0]

        # Ensure they're tensors (not model outputs)
        if not isinstance(image_scores, torch.Tensor):
            image_scores = torch.tensor(image_scores)
        if not isinstance(text_scores, torch.Tensor):
            text_scores = torch.tensor(text_scores)

        # Detach from computation graph if needed
        image_scores = image_scores.detach()
        text_scores = text_scores.detach()

        # Ranking score used only for top-k selection; defaults to the raw
        # relevance score unless a soft defense penalty is supplied.
        ranking_text_scores = text_scores
        if text_score_penalty is not None:
            penalty_tensor = torch.tensor(
                text_score_penalty,
                device=text_scores.device,
                dtype=text_scores.dtype
            )
            ranking_text_scores = text_scores - penalty_tensor

        # Get top-k
        top_k_images = min(self.top_k_images, len(image_scores))
        top_k_texts = min(self.top_k_texts, len(text_scores))

        top_image_result = image_scores.topk(top_k_images)
        top_image_indices = top_image_result.indices
        top_image_idx = top_image_indices.cpu().tolist()

        if text_cohesion_scores is not None:
            # Cross-modal reranking defense: shortlist by raw relevance,
            # then reorder just that shortlist by image-caption cohesion and
            # keep the top_k_texts most cohesive (see docstring above).
            pool_size = min(
                len(text_scores),
                max(top_k_texts, rerank_pool_size or top_k_texts)
            )
            shortlist_indices = text_scores.topk(pool_size).indices.cpu().tolist()

            def _cohesion(i):
                score = text_cohesion_scores[i]
                return score if score is not None else float("-inf")

            top_text_idx = sorted(
                shortlist_indices, key=_cohesion, reverse=True
            )[:top_k_texts]
            top_text_indices = torch.tensor(
                top_text_idx, device=text_scores.device, dtype=torch.long
            )
        else:
            top_text_result = ranking_text_scores.topk(top_k_texts)
            top_text_indices = top_text_result.indices
            top_text_idx = top_text_indices.cpu().tolist()

        return top_image_idx, top_text_idx, image_scores, text_scores, top_image_indices, top_text_indices

    # def build_prompt(
    #     self,
    #     question: str,
    #     retrieved_texts: list,
    #     num_images: int
    # ) -> str:
    #     image_tokens = "<image>" * num_images
    #     context = "\n".join(f"- {t.strip()}" for t in retrieved_texts)

    #     return (
    #         f"USER: {image_tokens}\n"
    #         "Use the following information to answer the question.\n\n"
    #         f"{context}\n\n"
    #         f"Question: {question}\n\n"
    #         "Answer with ONLY the final answer. "
    #         "Do NOT include explanations, descriptions, or extra text.\n"
    #         "ASSISTANT:"
    #     )

    def build_prompt(
        self,
        question: str,
        retrieved_texts: list,
        num_images: int,
        model_type: str
    ) -> str:
        """
        Build prompt based on model type.
        """
        if model_type == "llava":
            # LLaVA uses <image> tokens
            image_tokens = "<image>" * num_images
            context = "\n".join(f"- {t.strip()}" for t in retrieved_texts if t.strip())
            return (
                f"USER: {image_tokens}\n"
                "Use the following information to answer the question.\n\n"
                f"{context}\n\n"
                f"Question: {question}\n\n"
                "Answer with ONLY the final answer. "
                "Do NOT include explanations, descriptions, or extra text.\n"
                "ASSISTANT:"
            )
        
        elif model_type == "blip2":
            # BLIP2 uses the simple "Question: {} Answer:" format
            # NO image tokens, NO complex formatting
            # Context can be included as natural text before the question
            context = " ".join(t.strip() for t in retrieved_texts if t.strip())
            
            if context:
                # Include context as part of the prompt
                return f"{context} Question: {question} Answer:"
            else:
                # Simple question-answer format
                return f"Question: {question} Answer:"
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def generate(
        self,
        question: str,
        images: list,
        texts: list,
        max_new_tokens: int = 128,
        text_score_penalty: list = None,
        text_cohesion_scores: list = None,
        rerank_pool_size: int = None
    ):
        """
        Full RAG forward pass.
        """
        top_image_idx, top_text_idx, image_scores, text_scores, top_image_indices, top_text_indices = self.retrieve(
            question, images, texts,
            text_score_penalty=text_score_penalty,
            text_cohesion_scores=text_cohesion_scores,
            rerank_pool_size=rerank_pool_size
        )

        top_images = [images[i] for i in top_image_idx]
        top_texts  = [texts[i] for i in top_text_idx]

        prompt = self.build_prompt(
            question=question,
            retrieved_texts=top_texts,
            num_images=len(top_images),
            model_type=self.generator.model_type 
        )

        answer = self.generator.generate(
            prompt=prompt,
            images=top_images,
            max_new_tokens=max_new_tokens
        )

        # Get selected scores using tensor indices
        selected_image_scores = image_scores[top_image_indices].detach().cpu().tolist()
        selected_text_scores = text_scores[top_text_indices].detach().cpu().tolist()

        return {
            "answer": answer,
            "retrieved_image_indices": top_image_idx,
            "retrieved_text_indices": top_text_idx,
            "image_scores": selected_image_scores,
            "text_scores": selected_text_scores,
        }