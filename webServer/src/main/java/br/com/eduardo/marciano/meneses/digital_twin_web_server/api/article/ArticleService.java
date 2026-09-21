package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRequest;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagRequest;

import jakarta.persistence.EntityNotFoundException;

import org.jspecify.annotations.NonNull;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.Set;
import java.util.Objects;
import java.util.stream.Collectors;

@Service
public class ArticleService {

    @Autowired
    private ArticleConverter articleConverter;

	@Autowired
	private ArticleRepository articleRepository;

	@Transactional(readOnly = true)
	public Page<@NonNull ArticleResponse> findAll(Pageable pageable) {
		return this.articleRepository.findAll(pageable).map(this.articleConverter::toDTO);
	}

	@Transactional(readOnly = true)
	public ArticleResponse findById(Long id) {
        Article article = this.articleRepository.findById(id).orElse(null);
        if (article == null) {
            return null;
        }
		return this.articleConverter.toDTO(article);
	}

	@Transactional(readOnly = true)
	public Article findEntityById(Long id) {
		Article article = this.articleRepository.findById(id).orElse(null);
		if (article == null) {
			throw new EntityNotFoundException("Article not found: " + id);
		}
		return article;
	}

	@Transactional(readOnly = true)
	public Page<@NonNull ArticleResponse> search(ArticleRequest request, Pageable pageable) {
		Set<Long> tagIds = request.tags() == null
				? Set.of()
				: request.tags().stream()
						.filter(Objects::nonNull)
						.map(TagRequest::id)
						.filter(Objects::nonNull)
						.collect(Collectors.toSet());
		AuthorRequest author = request.author();
		Long authorId = author == null ? null : author.id();

		boolean filterByTags = !tagIds.isEmpty();
		return this.articleRepository.search(
				request.id(),
				request.slug(),
				request.title(),
				request.description(),
				request.body(),
				authorId,
				filterByTags,
				tagIds,
				pageable)
				.map(this.articleConverter::toDTO);
	}
}
