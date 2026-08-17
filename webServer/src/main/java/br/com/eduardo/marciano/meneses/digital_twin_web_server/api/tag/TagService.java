package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import jakarta.persistence.EntityNotFoundException;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.HashSet;
import java.util.List;
import java.util.Set;

@Service
public class TagService {

	@Autowired
	private TagRepository tagRepository;

	@Autowired
	private TagConverter tagConverter;

	@Transactional
	public TagResponse create(TagRequest request) {
		Tag tag = this.tagConverter.toEntity(request);
		return this.tagConverter.toDTO(this.tagRepository.save(tag));
	}

	@Transactional(readOnly = true)
	public Set<Tag> findEntitiesByIds(Set<Long> ids) {
		if (ids == null || ids.isEmpty()) {
			return new HashSet<>();
		}
		Set<Long> uniqueIds = new HashSet<>(ids);
		List<Tag> tags = this.tagRepository.findAllById(uniqueIds);
		if (tags.size() != uniqueIds.size()) {
			throw new EntityNotFoundException("One or more tags were not found");
		}
		return new HashSet<>(tags);
	}
}
