package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import org.springframework.stereotype.Component;

import java.util.HashSet;
import java.util.Set;

@Component
public class TagConverter {

	public TagResponse toDTO(Tag tag) {
		if (tag == null) {
			return null;
		}
		return new TagResponse(tag.getId(), tag.getName());
	}

	public Tag toEntity(TagRequest request) {
		if (request == null) {
			return null;
		}
		return new Tag(request.id(), request.name());
	}

	public Set<Tag> toEntity(Set<TagRequest> tagsRequest) {
		Set<Tag> tags = new HashSet<>();
		if (tagsRequest == null) {
			return tags;
		}
        for (TagRequest tagRequest : tagsRequest) {
			Tag tag = this.toEntity(tagRequest);
			if (tag != null) {
				tags.add(tag);
			}
        }
		return tags;
	}
}
