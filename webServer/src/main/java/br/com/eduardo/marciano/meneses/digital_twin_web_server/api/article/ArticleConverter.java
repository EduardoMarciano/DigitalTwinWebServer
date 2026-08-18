package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.Author;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorService;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.Tag;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagConverter;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagResponse;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagService;
import jakarta.persistence.EntityNotFoundException;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;

import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.Objects;
import java.util.stream.Collectors;

@Component
public class ArticleConverter {

    @Autowired
    private TagService tagService;

	@Autowired
	private TagConverter tagConverter;

	@Autowired
	private AuthorService authorService;

	@Transactional
	public ArticleResponse toDTO(Article article) {
        List<TagResponse> tags = article.getTags() == null
				? List.of()
				: article.getTags().stream()
						.filter(Objects::nonNull)
						.map(this.tagConverter::toDTO)
						.collect(Collectors.toList());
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

	@Transactional
	public Article toEntity(ArticleRequest request) {
        Set<Tag> tags = new HashSet<>();
        if (request.tags() != null && !request.tags().isEmpty()) {
            tags = this.tagService.findEntitiesByRequestTags(request.tags());
        }
		Author author = this.authorService.findEntityByRequestAuthor(request.author());
        if (author == null) {
            throw new EntityNotFoundException("The author could not be found.");
        }
		return new Article(
				request.id(), request.slug(), request.title(), request.description(), request.body(), author, tags);
	}
}
