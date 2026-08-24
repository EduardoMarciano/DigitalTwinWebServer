package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;

@Component
public class TagConverter {

	@Transactional
	public TagResponse toDTO(Tag tag) {
		return new TagResponse(
				tag.getId(),
				tag.getName());
	}

	@Transactional
	public Tag toEntity(TagRequest request) {
		return new Tag(request.id(), request.name());
	}
}
