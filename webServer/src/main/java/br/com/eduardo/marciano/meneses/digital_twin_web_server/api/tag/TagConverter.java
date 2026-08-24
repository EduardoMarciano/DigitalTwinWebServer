package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.Article;
import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;

import java.util.Set;
import java.util.stream.Collectors;

@Component
public class TagConverter {

	@Transactional
	public TagResponse toDTO(Tag tag) {
		return new TagResponse(
                tag.getId(),
                tag.getName(),
                tag.getArticles().stream().map(Article::getId).collect(Collectors.toSet()));
	}

	@Transactional
	public Tag toEntity(TagRequest request) {
		return new Tag(request.id(), request.name());
	}
}
