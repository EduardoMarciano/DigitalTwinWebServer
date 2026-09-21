package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagConverter;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagResponse;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;

import java.util.Set;
import java.util.Objects;
import java.util.stream.Collectors;

@Component
public class ArticleConverter {

	@Autowired
	private TagConverter tagConverter;

	@Transactional
	public ArticleResponse toDTO(Article article) {
        Set<TagResponse> tags = article.getTags() == null
				? Set.of()
				: article.getTags().stream()
						.filter(Objects::nonNull)
						.map(this.tagConverter::toDTO)
						.collect(Collectors.toSet());
		Long authorId = article.getAuthor() == null ? null : article.getAuthor().getId();
		return new ArticleResponse(
				article.getId(),
				article.getSlug(),
				article.getTitle(),
				article.getDescription(),
				article.getBody(),
				authorId,
				tags,
				article.getCreatedAt(),
				article.getUpdatedAt());
	}
}
