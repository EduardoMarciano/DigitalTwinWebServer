package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.Author;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorConverter;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.Tag;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagConverter;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagResponse;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

import java.util.Set;
import java.util.Objects;
import java.util.stream.Collectors;

@Component
public class ArticleConverter {

	@Autowired
	private TagConverter tagConverter;

    @Autowired
    private AuthorConverter authorConverter;

	public ArticleResponse toDTO(Article article) {
		if (article == null) {
			return null;
		}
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

	public Article toEntity(ArticleRequest request) {
		if (request == null) {
			return null;
		}
		Set<Tag> tags = this.tagConverter.toEntity(request.tags());
		Author author = this.authorConverter.toEntity(request.author());
        return new Article(
                request.id(), request.slug(), request.title(), request.description(), request.body(), author, tags);
	}
}
